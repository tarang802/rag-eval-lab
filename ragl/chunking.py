"""Chunkers. Each one is a pure function of (document text, params)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from ragl.corpus import Document
from ragl.hashing import hash_obj, sha256_text


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str

    @property
    def text_hash(self) -> str:
        return sha256_text(self.text)


def make_chunk(doc: Document, start: int, end: int) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.doc_id}#{start}-{end}",
        doc_id=doc.doc_id,
        start=start,
        end=end,
        text=doc.text[start:end],
    )


class Chunker(Protocol):
    name: str  # includes a version suffix, e.g. "fixed@1"

    @property
    def params(self) -> dict: ...

    def split(self, doc: Document) -> list[Chunk]: ...


def chunk_documents(chunker: Chunker, documents: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in sorted(documents, key=lambda d: d.doc_id):
        chunks.extend(chunker.split(doc))
    return chunks


def chunk_set_content_hash(chunks: list[Chunk]) -> str:
    """Identity of a chunk set's content, independent of database row ids."""
    return hash_obj(sorted([c.chunk_id, c.text_hash] for c in chunks))


def _windows(text: str, start: int, stop: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Fixed windows over text[start:stop], ends pulled back to whitespace in the last fifth."""
    spans: list[tuple[int, int]] = []
    while start < stop:
        end = min(start + size, stop)
        if end < stop:
            floor = start + (size * 4) // 5
            cut = max(text.rfind(" ", floor, end), text.rfind("\n", floor, end))
            if cut > start:
                end = cut
        spans.append((start, end))
        if end >= stop:
            break
        start = max(end - overlap, start + 1)
    return spans


class FixedSizeChunker:
    """Windows of ``size`` characters advancing by ``size - overlap``.

    A window end is pulled back to the last whitespace in its final fifth so
    words are not cut in half; otherwise the cut is exact.
    """

    name = "fixed@1"

    def __init__(self, size: int = 800, overlap: int = 100):
        if size <= 0 or overlap < 0 or overlap >= size:
            raise ValueError("need size > 0 and 0 <= overlap < size")
        self.size = size
        self.overlap = overlap

    @property
    def params(self) -> dict:
        return {"size": self.size, "overlap": self.overlap}

    def split(self, doc: Document) -> list[Chunk]:
        return [make_chunk(doc, s, e) for s, e in _windows(doc.text, 0, len(doc.text), self.size, self.overlap)]


_TABLE_LINE = re.compile(r"^\s*\|")
_HEADING_LINE = re.compile(r"^\s*#{1,6}\s")
_BLOCK = re.compile(r"\S.*?(?=\n[ \t]*\n|\Z)", re.DOTALL)


class StructureChunker:
    """Packs paragraphs, headings and tables into chunks of at most ``max_chars``.

    Blocks are separated by blank lines. A markdown table is one block and is
    never split, even when it is longer than ``max_chars``; any other
    oversized block falls back to fixed-size windows. A heading starts a new
    chunk so a section's title travels with its body.
    """

    name = "structure@1"

    def __init__(self, max_chars: int = 1000):
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars

    @property
    def params(self) -> dict:
        return {"max_chars": self.max_chars}

    @staticmethod
    def blocks(text: str) -> list[tuple[int, int, str]]:
        """(start, end, kind) of each non-blank block; kind is table, heading or text."""
        out: list[tuple[int, int, str]] = []
        for match in _BLOCK.finditer(text):
            start, end = match.start(), match.end()
            body = text[start:end].rstrip()
            end = start + len(body)
            lines = body.split("\n")
            if all(_TABLE_LINE.match(line) for line in lines):
                kind = "table"
            elif _HEADING_LINE.match(lines[0]):
                kind = "heading"
            else:
                kind = "text"
            out.append((start, end, kind))
        return out

    def split(self, doc: Document) -> list[Chunk]:
        spans: list[tuple[int, int]] = []
        cur_start: int | None = None
        cur_end = 0

        for start, end, kind in self.blocks(doc.text):
            if end - start > self.max_chars and kind != "table":
                if cur_start is not None:
                    spans.append((cur_start, cur_end))
                    cur_start = None
                spans.extend(_windows(doc.text, start, end, self.max_chars, 0))
                continue
            if cur_start is not None and (kind == "heading" or end - cur_start > self.max_chars):
                spans.append((cur_start, cur_end))
                cur_start = None
            if cur_start is None:
                cur_start = start
            cur_end = end
        if cur_start is not None:
            spans.append((cur_start, cur_end))
        return [make_chunk(doc, s, e) for s, e in spans]


CHUNKERS = {"fixed": FixedSizeChunker, "structure": StructureChunker}


def build_chunker(name: str, **params) -> Chunker:
    base = name.split("@", 1)[0]
    if base not in CHUNKERS:
        raise ValueError(f"unknown chunker {name!r}; choose from {sorted(CHUNKERS)}")
    return CHUNKERS[base](**params)
