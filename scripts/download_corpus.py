#!/usr/bin/env python3
"""Télécharge des manuels industriels en PDF depuis Internet Archive (aucun modèle).

    python scripts/download_corpus.py --limit 20            # essai
    python scripts/download_corpus.py --limit 1200          # corpus complet, à lancer la nuit

Reprise automatique : relancer la commande continue là où elle s'était arrêtée.
Droits : la plupart de ces manuels restent sous le droit d'auteur de leur fabricant. Usage personnel
et expérimentation seulement ; ne pas redistribuer les PDF (data/corpus est dans .gitignore).
La licence déclarée de chaque document est notée dans manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import httpx

TOPICS = {
    "automates": 'title:("programmable controller" OR "PLC" OR "simatic" OR "allen-bradley" OR "modicon")',
    "cnc": 'title:("fanuc" OR "CNC" OR "machining center" OR "milling machine" OR "lathe") AND title:(maintenance OR service OR operator OR manual)',
    "variateurs": 'title:("variable frequency drive" OR "AC drive" OR "servo drive" OR "servo amplifier" OR "motor drive")',
    "groupes_electrogenes": 'title:("onan" OR "genset" OR "generator set") AND title:(service OR maintenance OR operator)',
    "pompes_hydraulique": 'title:("centrifugal pump" OR "hydraulic pump" OR "hydraulic system" OR "hydraulic press") AND title:(manual OR maintenance OR service)',
    "compresseurs": 'title:("air compressor" OR "screw compressor" OR "refrigeration") AND title:(service OR maintenance OR instruction)',
    "soudage": 'title:("welder" OR "welding machine") AND title:(manual OR service OR operator)',
    "robots": 'title:("industrial robot" OR "robot controller" OR "motoman" OR "unimate") AND title:(manual OR maintenance)',
}
# « PLC » désigne aussi des sociétés britanniques ; les autres langues ne sont pas gérées par la recherche.
EXCLUDED = (
    'NOT title:("annual report" OR "annual reports" OR catalog OR brochure)'
    " AND NOT language:(jpn OR Japanese OR chi OR Chinese OR rus OR Russian)"
)
FIELDS = ["identifier", "file", "title", "topic", "language", "license", "source_url", "sha1", "bytes"]
PDF_FORMATS = ("Text PDF", "Additional Text PDF", "Image Container PDF")


def get(client: httpx.Client, url: str, **kwargs) -> httpx.Response:
    for attempt in range(5):
        try:
            response = client.get(url, **kwargs)
            if response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
                return response
        except httpx.TransportError:
            if attempt == 4:
                raise
        time.sleep(3 * 2**attempt)
    raise RuntimeError(f"Échec répété : {url}")


def identifiers(client: httpx.Client, topic: str) -> Iterator[str]:
    query = f"mediatype:texts AND format:PDF AND collection:(manuals OR manuals_contributions) AND ({TOPICS[topic]}) AND {EXCLUDED}"
    for page in range(1, 101):
        params = {
            "q": query,
            "fl[]": "identifier",
            "sort[]": "downloads desc",
            "rows": 100,
            "page": page,
            "output": "json",
        }
        found = get(client, "https://archive.org/advancedsearch.php", params=params).json()["response"]["docs"]
        yield from (d["identifier"] for d in found)
        if len(found) < 100:
            return


def interleaved(client: httpx.Client) -> Iterator[tuple[str, str]]:
    """Alterne les thèmes, pour qu'un petit corpus reste varié."""
    streams = {topic: identifiers(client, topic) for topic in TOPICS}
    while streams:
        for topic in list(streams):
            if (identifier := next(streams[topic], None)) is None:
                del streams[topic]
            else:
                yield topic, identifier


def fetch(client: httpx.Client, topic: str, identifier: str, folder: Path, max_bytes: int) -> dict | None:
    info = get(client, f"https://archive.org/metadata/{quote(identifier)}").json()
    meta = info.get("metadata", {})
    if info.get("is_dark") or meta.get("access-restricted-item") == "true":
        return None
    candidates = [
        f
        for f in info.get("files", [])
        if f.get("format") in PDF_FORMATS and f.get("private") != "true" and 20_000 < int(f.get("size", 0)) <= max_bytes
    ]
    if not candidates:
        return None
    chosen = min(candidates, key=lambda f: PDF_FORMATS.index(f["format"]))
    url = f"https://archive.org/download/{quote(identifier)}/{quote(chosen['name'])}"
    data = get(client, url).content
    sha1 = hashlib.sha1(data, usedforsecurity=False).hexdigest()
    if not data.startswith(b"%PDF") or chosen.get("sha1", sha1) != sha1:
        return None
    name = re.sub(r"[^\w.-]+", "_", identifier)[:120] + ".pdf"
    target = folder / topic / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(target)

    def text(key: str) -> str:
        value = meta.get(key, "")
        return "; ".join(value) if isinstance(value, list) else str(value)

    return {
        "identifier": identifier, "file": target.relative_to(folder).as_posix(), "title": text("title"), "topic": topic,
        "language": text("language"), "license": text("licenseurl") or "non déclarée",
        "source_url": f"https://archive.org/details/{identifier}", "sha1": sha1, "bytes": len(data),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=20, help="nombre total de PDF voulus")
    parser.add_argument("--max-mb", type=int, default=25, help="taille maximale d'un PDF")
    parser.add_argument("--output", type=Path, default=Path("data/corpus"))
    parser.add_argument(
        "--workers", type=int, default=3, choices=range(1, 5), help="rester raisonnable avec archive.org"
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8"))) if manifest.exists() else []
    seen, hashes = {r["identifier"] for r in rows}, {r["sha1"] for r in rows}
    count, skipped = len(rows), 0

    with (
        httpx.Client(timeout=120, follow_redirects=True, headers={"User-Agent": "corpus-downloader/1.0"}) as client,
        manifest.open("a", newline="", encoding="utf-8") as out,
        ThreadPoolExecutor(args.workers) as executor,
    ):
        writer = csv.DictWriter(out, FIELDS)
        if not rows:
            writer.writeheader()
        stream = ((t, i) for t, i in interleaved(client) if i not in seen)
        while count < args.limit:
            batch = []
            while len(batch) < min(args.workers * 2, args.limit - count) and (item := next(stream, None)):
                if item[1] not in seen:
                    seen.add(item[1])
                    batch.append(item)
            if not batch:
                print("Plus aucun résultat : ajouter des thèmes dans TOPICS ou augmenter --max-mb.")
                break
            futures = [executor.submit(fetch, client, t, i, args.output, args.max_mb * 1024 * 1024) for t, i in batch]
            for (_, identifier), future in zip(batch, futures, strict=True):
                try:
                    row = future.result()
                except Exception as exc:
                    print(f"  échec {identifier} : {exc}", file=sys.stderr)
                    row = None
                if row is None or row["sha1"] in hashes:
                    if row:
                        (args.output / row["file"]).unlink()
                    skipped += 1
                    continue
                hashes.add(row["sha1"])
                writer.writerow(row)
                out.flush()
                count += 1
                print(f"[{count}/{args.limit}] {row['bytes'] / 1e6:5.1f} Mo  {row['file']}")
    print(f"Terminé : {count} PDF dans {args.output} ({skipped} ignorés).")


if __name__ == "__main__":
    main()
