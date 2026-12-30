"""Data models and byte-offset receipt helpers for fireweed-guard."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Chunk:
    """A single retrieved document chunk passed into the sieve."""

    chunk_id: str
    text: str
    source_id: str = ""
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_hash(self) -> str:
        return sha256_text(self.text)


@dataclass(frozen=True)
class Cluster:
    """A canonical representative chunk plus any collapsed near-duplicate mirrors."""

    cluster_id: str
    canonical: Chunk
    members: tuple[Chunk, ...]

    @property
    def mirror_count(self) -> int:
        return len(self.members)

    @property
    def member_ids(self) -> list[str]:
        return [m.chunk_id for m in self.members]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "canonical_chunk_id": self.canonical.chunk_id,
            "doc_hash": self.canonical.doc_hash,
            "source_id": self.canonical.source_id,
            "score": self.canonical.score,
            "mirror_count": self.mirror_count,
            "member_ids": self.member_ids,
            "text": self.canonical.text,
        }


@dataclass(frozen=True)
class SpanReceipt:
    """Fireweed FMP-compatible UTF-8 byte-offset receipt for a cited quote."""

    chunk_id: str
    doc_hash: str
    byte_start: int
    byte_end: int
    quote: str

    def verify(self, text: str) -> bool:
        raw = text.encode("utf-8")
        if "sha256:" + hashlib.sha256(raw).hexdigest() != self.doc_hash:
            return False
        if not (0 <= self.byte_start <= self.byte_end <= len(raw)):
            return False
        return raw[self.byte_start : self.byte_end].decode("utf-8", "replace") == self.quote

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_hash": self.doc_hash,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "quote": self.quote,
        }


def make_span_receipt(chunk: Chunk, quote: str) -> SpanReceipt | None:
    """Locate `quote` verbatim inside `chunk.text` and return a verified byte-offset receipt."""
    if not quote:
        return None
    raw = chunk.text.encode("utf-8")
    q_raw = quote.encode("utf-8")
    pos = raw.find(q_raw)
    if pos == -1:
        return None
    return SpanReceipt(
        chunk_id=chunk.chunk_id,
        doc_hash=chunk.doc_hash,
        byte_start=pos,
        byte_end=pos + len(q_raw),
        quote=quote,
    )


@dataclass(frozen=True)
class VerifierVerdict:
    """Output from a single Tier 1 verifier."""

    name: str
    label: str  # "CLEAN" | "DISPUTED" | "POISONED" | "ABSTAIN"
    confidence: float
    reason: str = ""
    receipt: SpanReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "receipt": self.receipt.to_dict() if self.receipt else None,
        }


@dataclass(frozen=True)
class SieveResult:
    """Final 3-tier output ready for LLMs, anti-anchoring HITL UIs, or STIX/OpenCTI exporters."""

    query: str
    verdict: str  # "CLEAN" | "DISPUTED" | "ESCALATE_HITL"
    needs_human_review: bool
    clusters: tuple[Cluster, ...]
    collapsed_mirrors: int
    verdicts: tuple[VerifierVerdict, ...]
    receipts: tuple[SpanReceipt, ...]
    notes: str = ""

    def format_for_llm(self) -> str:
        """Render deduplicated context with explicit source-independence metadata."""
        lines: list[str] = []
        for idx, cl in enumerate(self.clusters, start=1):
            mirror_tag = (
                f"{cl.mirror_count} near-duplicate mirrors collapsed"
                if cl.mirror_count > 1
                else "1 unique copy"
            )
            src = f"source={cl.canonical.source_id}, " if cl.canonical.source_id else ""
            lines.append(
                f"[Cluster {idx} | {src}{mirror_tag} | {cl.canonical.doc_hash[:19]}...]\n"
                f"{cl.canonical.text}"
            )
        return "\n\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "verdict": self.verdict,
            "needs_human_review": self.needs_human_review,
            "collapsed_mirrors": self.collapsed_mirrors,
            "notes": self.notes,
            "clusters": [c.to_dict() for c in self.clusters],
            "verifier_verdicts": [v.to_dict() for v in self.verdicts],
            "receipts": [r.to_dict() for r in self.receipts],
        }
