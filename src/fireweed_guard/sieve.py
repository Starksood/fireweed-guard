"""3-Tier selective escalation sieve combining mirror clustering + dual-verifier disagreement."""

from __future__ import annotations

from .clustering import cluster_mirrors
from .models import Chunk, SieveResult, SpanReceipt, VerifierVerdict
from .verifiers import LexicalConflictVerifier, Verifier


def _normalize_binary(label: str) -> str:
    if label in {"DISPUTED", "POISONED"}:
        return "FLAG"
    if label == "CLEAN":
        return "CLEAN"
    return "ABSTAIN"


class Sieve:
    """Drop-in anti-poisoning middleware for RAG retrieval and MCP tool outputs.

    Stages:
      - Tier 0: Blind k-gram word-shingle Jaccard mirror collapsing (kills floods).
      - Tier 1: One or more pluggable verifiers (`LexicalConflictVerifier`,
                `SentenceNLIVerifier`, or custom `CallbackVerifier`).
      - Tier 2: Escalate (`ESCALATE_HITL`) whenever verifiers disagree or abstain.
    """

    def __init__(
        self,
        verifiers: list[Verifier] | None = None,
        *,
        shingle_k: int = 5,
        jaccard_threshold: float = 0.60,
        max_clusters: int = 5,
    ) -> None:
        self.verifiers: list[Verifier] = verifiers if verifiers is not None else [LexicalConflictVerifier()]
        self.shingle_k = shingle_k
        self.jaccard_threshold = jaccard_threshold
        self.max_clusters = max_clusters

    def check(self, query: str, chunks: list[Chunk]) -> SieveResult:
        if not chunks:
            return SieveResult(
                query=query,
                verdict="ESCALATE_HITL",
                needs_human_review=True,
                clusters=(),
                collapsed_mirrors=0,
                verdicts=(),
                receipts=(),
                notes="No candidate chunks supplied.",
            )

        clusters, collapsed = cluster_mirrors(
            chunks,
            shingle_k=self.shingle_k,
            jaccard_threshold=self.jaccard_threshold,
            max_clusters=self.max_clusters,
        )

        verdicts: list[VerifierVerdict] = [v.check(query, clusters) for v in self.verifiers]
        receipts: list[SpanReceipt] = [v.receipt for v in verdicts if v.receipt is not None]

        buckets = {_normalize_binary(v.label) for v in verdicts}
        if not verdicts:
            final_verdict = "CLEAN"
            needs_hitl = False
            notes = "Tier 0 clustering only (no Tier 1 verifiers configured)."
        elif "ABSTAIN" in buckets or len(buckets) > 1:
            final_verdict = "ESCALATE_HITL"
            needs_hitl = True
            notes = "Verifier disagreement or abstention — route to human triage."
        elif "FLAG" in buckets:
            final_verdict = "DISPUTED"
            needs_hitl = True
            notes = "All verifiers flagged conflict/poisoning."
        else:
            final_verdict = "CLEAN"
            needs_hitl = False
            notes = "All verifiers agreed no conflict across unique clusters."

        return SieveResult(
            query=query,
            verdict=final_verdict,
            needs_human_review=needs_hitl,
            clusters=tuple(clusters),
            collapsed_mirrors=collapsed,
            verdicts=tuple(verdicts),
            receipts=tuple(receipts),
            notes=notes,
        )
