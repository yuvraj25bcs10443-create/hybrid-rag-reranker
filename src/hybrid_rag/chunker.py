"""Heading-aware sliding-window chunker for technical documentation."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed documentation chunk with metadata."""

    chunk_id: str
    doc_id: str
    title: str
    text: str


def chunk_document(
    doc_id: str,
    title: str,
    text: str,
    chunk_size_words: int = 80,
    overlap_words: int = 20,
) -> list[DocumentChunk]:
    """Split a document into overlapping word windows while preserving section headings."""
    if chunk_size_words <= overlap_words:
        raise ValueError("chunk_size_words must be greater than overlap_words.")

    sections = re.split(r"(?m)^(?=#{1,3}\s+)", text.strip())
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for section in sections:
        section = section.strip()
        if not section:
            continue
        lines = section.splitlines()
        section_title = title
        body = section
        if lines and lines[0].startswith("#"):
            section_title = f"{title} :: {lines[0].lstrip('# ').strip()}"
            body = "\n".join(lines[1:]).strip() or lines[0].lstrip("# ").strip()

        words = body.split()
        if len(words) <= chunk_size_words:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_c{chunk_idx}",
                    doc_id=doc_id,
                    title=section_title,
                    text=body,
                )
            )
            chunk_idx += 1
            continue

        step = chunk_size_words - overlap_words
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size_words]
            if not window:
                break
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_c{chunk_idx}",
                    doc_id=doc_id,
                    title=section_title,
                    text=" ".join(window),
                )
            )
            chunk_idx += 1
            if start + chunk_size_words >= len(words):
                break

    return chunks
