"""Drop-in wrapper showing how to guard any retriever returning (id, text, source, score) tuples."""

from __future__ import annotations

from typing import Iterable

from fireweed_guard import Chunk, Sieve, SieveResult


def guard_retrieval(
    sieve: Sieve,
    query: str,
    raw_hits: Iterable[tuple[str, str, str, float]],
) -> SieveResult:
    """Adapt Chroma / Qdrant / pgvector / BM25 results into a 3-tier SieveResult."""
    chunks = [Chunk(chunk_id=cid, text=text, source_id=src, score=score) for cid, text, src, score in raw_hits]
    return sieve.check(query, chunks)
