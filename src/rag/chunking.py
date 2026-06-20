"""Document chunking.

Retrieval works on *chunks*, not whole documents: a chunk is small enough to be
a precise unit of evidence but large enough to carry context. We split on word
boundaries into windows of ``chunk_size`` words with ``overlap`` words shared
between neighbours, so a fact that straddles a boundary still appears intact in
at least one chunk.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    """A retrievable unit of text, traceable back to its source document."""
    chunk_id: str
    doc_id: str
    title: str
    text: str


def chunk_document(
    doc_id: str, title: str, text: str, chunk_size: int = 60, overlap: int = 15
) -> list[Chunk]:
    """Split one document's text into overlapping word windows."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    i = 0
    n = 0
    while i < len(words):
        window = words[i:i + chunk_size]
        chunks.append(Chunk(
            chunk_id=f"{doc_id}#{n}",
            doc_id=doc_id,
            title=title,
            text=" ".join(window),
        ))
        if i + chunk_size >= len(words):
            break
        i += step
        n += 1
    return chunks


def chunk_corpus(
    documents: list[dict], chunk_size: int = 60, overlap: int = 15
) -> list[Chunk]:
    """Chunk a whole corpus (list of {id, title, text} dicts)."""
    chunks: list[Chunk] = []
    for doc in documents:
        chunks.extend(chunk_document(
            doc["id"], doc.get("title", doc["id"]), doc["text"],
            chunk_size=chunk_size, overlap=overlap,
        ))
    return chunks
