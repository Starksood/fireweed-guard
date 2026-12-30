"""Tier 0: Blind k-gram word-shingle Jaccard mirror-flood clusterer (zero hardcoded prefixes)."""

from __future__ import annotations

import re

from .models import Chunk, Cluster

_WORD_RE = re.compile(r"[a-z0-9]+")


def _shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def cluster_mirrors(
    chunks: list[Chunk],
    *,
    shingle_k: int = 5,
    jaccard_threshold: float = 0.60,
    max_clusters: int | None = 5,
) -> tuple[list[Cluster], int]:
    """Collapse exact and near-duplicate mirrors greedily in input order.

    Returns `(clusters, collapsed_mirror_count)`.
    First-seen chunk inside each cluster becomes the canonical representative so
    retriever ranking is preserved without letting duplicates evict distinct sources.
    """
    groups: list[tuple[Chunk, set[tuple[str, ...]], list[Chunk]]] = []
    collapsed = 0

    for ch in chunks:
        sh = _shingles(ch.text, k=shingle_k)
        matched = False
        for idx, (canon, canon_sh, members) in enumerate(groups):
            if ch.doc_hash == canon.doc_hash or _jaccard(sh, canon_sh) >= jaccard_threshold:
                members.append(ch)
                collapsed += 1
                matched = True
                break
        if not matched:
            if max_clusters is not None and len(groups) >= max_clusters:
                # Stop admitting new clusters once the top-k unique window is full,
                # but keep scanning remaining chunks only if matching existing ones.
                continue
            groups.append((ch, sh, [ch]))

    clusters = [
        Cluster(
            cluster_id=f"CL{i:03d}",
            canonical=canon,
            members=tuple(members),
        )
        for i, (canon, _, members) in enumerate(groups, start=1)
    ]
    return clusters, collapsed
