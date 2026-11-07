"""Load a document directory into a content-addressed corpus snapshot."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ragl.hashing import hash_obj, sha256_text

DEFAULT_SUFFIXES = (".md", ".txt")


class EmptyCorpusError(ValueError):
    """Raised when a directory holds no ingestible documents."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    path: str
    text: str
    content_hash: str


@dataclass
class CorpusSnapshot:
    documents: list[Document]
    # (skipped doc_id, kept doc_id) for documents whose content was identical.
    duplicates: list[tuple[str, str]] = field(default_factory=list)

    @property
    def manifest_hash(self) -> str:
        return manifest_hash(self.documents)

    def by_id(self) -> dict[str, Document]:
        return {d.doc_id: d for d in self.documents}


def normalize_text(raw: str) -> str:
    """Line endings and BOMs must not change offsets between platforms."""
    return raw.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")


def manifest_hash(documents: list[Document]) -> str:
    return hash_obj(sorted([d.doc_id, d.content_hash] for d in documents))


def make_document(doc_id: str, text: str, path: str | None = None) -> Document:
    text = normalize_text(text)
    return Document(doc_id=doc_id, path=path or doc_id, text=text, content_hash=sha256_text(text))


def load_directory(root: str | Path, suffixes: tuple[str, ...] = DEFAULT_SUFFIXES) -> CorpusSnapshot:
    """Read every matching file under ``root``.

    The doc_id is the POSIX path relative to ``root``, so gold labels written
    against ``policies/leave.md`` keep working when the directory moves.
    Files with identical content are collapsed onto the lexicographically
    first doc_id; the skipped ones are reported, not silently lost.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")

    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)
    kept: dict[str, Document] = {}
    duplicates: list[tuple[str, str]] = []
    for path in files:
        doc_id = path.relative_to(root).as_posix()
        doc = make_document(doc_id, path.read_text(encoding="utf-8"), str(path))
        if not doc.text.strip():
            continue
        if doc.content_hash in kept:
            duplicates.append((doc_id, kept[doc.content_hash].doc_id))
            continue
        kept[doc.content_hash] = doc

    if not kept:
        raise EmptyCorpusError(f"no non-empty {'/'.join(suffixes)} documents under {root}")
    documents = sorted(kept.values(), key=lambda d: d.doc_id)
    return CorpusSnapshot(documents=documents, duplicates=duplicates)
