"""Découpage en chunks : on ne mélange ni deux sections, ni du texte et un tableau."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .parser import Block

MAX_CHARS = 1800  # environ 450 tokens : assez court pour rester précis, assez long pour une procédure
OVERLAP_CHARS = 200
MIN_CHARS = 40


@dataclass
class Chunk:
    content: str
    heading: str
    kind: Literal["text", "table"]
    page_start: int | None
    page_end: int | None

    def embedding_text(self, document_name: str) -> str:
        """Le titre du document et de la section donnent au vecteur le contexte absent du passage."""
        return "\n".join(part for part in (document_name, self.heading, self.content) if part)


def chunk_blocks(blocks: list[Block]) -> list[Chunk]:
    chunks: list[Chunk] = []
    pending: list[tuple[str, int | None]] = []
    heading = ""

    def flush(keep_overlap: bool = False) -> None:
        nonlocal pending
        if not pending:
            return
        content = "\n".join(text for text, _ in pending).strip()
        pages = [page for _, page in pending if page]
        if len(content) >= MIN_CHARS:
            chunks.append(Chunk(content, heading, "text", min(pages, default=None), max(pages, default=None)))
        tail: list[tuple[str, int | None]] = []
        if keep_overlap:
            size = 0
            for text, page in reversed(pending):
                if size + len(text) > OVERLAP_CHARS:
                    break
                tail.insert(0, (text, page))
                size += len(text)
        pending = tail

    for block in blocks:
        if block.kind == "table":
            flush()
            heading = block.heading
            chunks += [Chunk(t, block.heading, "table", block.page, block.page) for t in split_table(block.text)]
            continue
        if block.heading != heading:
            flush()
            pending, heading = [], block.heading
        for piece in _pieces(block.text):
            if pending and sum(len(t) + 1 for t, _ in pending) + len(piece) > MAX_CHARS:
                flush(keep_overlap=True)
            pending.append((piece, block.page))
    flush()
    return chunks


def _pieces(text: str) -> list[str]:
    """Lignes, puis phrases, puis coupe brute pour les textes sans ponctuation."""
    pieces: list[str] = []
    for line in filter(None, (raw.strip() for raw in text.splitlines())):
        if len(line) <= MAX_CHARS // 2:
            pieces.append(line)
            continue
        for sentence in re.split(r"(?<=[.!?;])\s+", line):
            step = MAX_CHARS // 2
            pieces += [sentence[i : i + step] for i in range(0, len(sentence), step)]
    return pieces


def split_table(markdown: str) -> list[str]:
    """Coupe un grand tableau entre deux lignes en répétant l'en-tête, sans lequel les valeurs n'ont plus de sens."""
    if len(markdown) <= MAX_CHARS:
        return [markdown] if len(markdown) >= MIN_CHARS else []
    lines = markdown.splitlines()
    has_header = len(lines) > 2 and re.fullmatch(r"[\s|:\-]+", lines[1]) is not None
    header, rows = (lines[:2], lines[2:]) if has_header else ([], lines)
    if sum(map(len, header)) > MAX_CHARS // 2:
        header, rows = [], lines
    parts: list[str] = []
    current: list[str] = []
    base = sum(len(line) + 1 for line in header)
    size = base
    for row in (piece for line in rows for piece in _hard_split(line)):
        if current and size + len(row) + 1 > MAX_CHARS:
            parts.append("\n".join(header + current))
            current, size = [], base
        current.append(row)
        size += len(row) + 1
    if current:
        parts.append("\n".join(header + current))
    return parts


def _hard_split(line: str) -> list[str]:
    step = MAX_CHARS
    return [line[i : i + step] for i in range(0, len(line), step)] or [line]
