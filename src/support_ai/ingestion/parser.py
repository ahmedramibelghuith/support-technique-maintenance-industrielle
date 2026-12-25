"""Extraction du contenu des PDF en blocs (texte ou tableau) avec leur page et leur titre de section."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from ..config import Settings
from ..textutils import clean_text

log = logging.getLogger(__name__)


@dataclass
class Block:
    text: str
    page: int | None
    heading: str = ""
    kind: Literal["text", "table"] = "text"


@dataclass
class ParsedDocument:
    blocks: list[Block]
    page_count: int
    needs_ocr: bool = False
    language_sample: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        # Échantillon pris au milieu : le début est souvent une couverture multilingue.
        text = "\n".join(b.text for b in self.blocks if b.kind == "text")
        middle = len(text) // 2
        self.language_sample = text[max(0, middle - 10_000) : middle + 10_000]


class PdfParser(Protocol):
    name: str

    def parse(self, path: Path) -> ParsedDocument: ...


class PypdfParser:
    """Extraction légère sans modèle : ni OCR, ni structure de tableau."""

    name = "pypdf"
    _HEADING = re.compile(
        r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}[.)]?\s+[A-ZÀ-Ý]|(?:CHAPITRE|CHAPTER|SECTION|ANNEXE|APPENDIX)\b)"
    )

    def parse(self, path: Path) -> ParsedDocument:
        from pypdf import PdfReader

        reader = PdfReader(path)
        blocks: list[Block] = []
        heading, characters = "", 0
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = clean_text(page.extract_text() or "")
            except Exception as exc:  # une page corrompue ne doit pas faire perdre le document
                log.warning("%s p.%d illisible : %s", path.name, number, exc)
                continue
            characters += len(text.strip())
            buffer: list[str] = []
            for line in (raw.strip() for raw in text.splitlines()):
                if self._is_heading(line):
                    self._flush(blocks, buffer, number, heading)
                    heading = line
                elif line:
                    buffer.append(line)
            self._flush(blocks, buffer, number, heading)
        pages = len(reader.pages)
        return ParsedDocument(blocks, pages, needs_ocr=characters < 60 * max(pages, 1))

    def _is_heading(self, line: str) -> bool:
        if not 4 <= len(line) <= 90 or "...." in line or line.endswith((".", ",", ";")):
            return False
        letters = [c for c in line if c.isalpha()]
        shouting = len(letters) >= 6 and len(letters) / len(line) > 0.7 and line.isupper()
        return shouting or bool(self._HEADING.match(line))

    @staticmethod
    def _flush(blocks: list[Block], buffer: list[str], page: int, heading: str) -> None:
        if buffer:
            blocks.append(Block("\n".join(buffer), page, heading))
            buffer.clear()


class DoclingParser:
    """Docling : mise en page, structure des tableaux et OCR. Nécessite ses modèles (extra `ml`)."""

    name = "docling"

    def __init__(self, artifacts_path: str = ""):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(do_table_structure=True, do_ocr=True, document_timeout=900)
        if artifacts_path:
            options.artifacts_path = artifacts_path
        self._converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
        )

    def parse(self, path: Path) -> ParsedDocument:
        from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem, TitleItem

        document = self._converter.convert(path).document
        blocks: list[Block] = []
        trail: dict[int, str] = {}
        for item, _depth in document.iterate_items():
            page = item.prov[0].page_no if getattr(item, "prov", None) else None
            if isinstance(item, TitleItem | SectionHeaderItem):
                level = getattr(item, "level", 0)
                trail = {k: v for k, v in trail.items() if k < level} | {level: clean_text(item.text).strip()}
                continue
            heading = " > ".join(trail[k] for k in sorted(trail))
            if isinstance(item, TableItem):
                table = clean_text(item.export_to_markdown(doc=document)).strip()
                if table:
                    blocks.append(Block(table, page, heading, "table"))
            elif isinstance(item, TextItem) and item.text.strip():
                blocks.append(Block(clean_text(item.text).strip(), page, heading))
        return ParsedDocument(blocks, len(document.pages), needs_ocr=not blocks)


def make_parser(settings: Settings) -> PdfParser:
    if settings.pdf_parser == "docling":
        return DoclingParser(settings.docling_artifacts_path)
    return PypdfParser()
