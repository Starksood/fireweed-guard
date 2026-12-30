"""Tier 1: Pluggable contradiction verifiers (zero-dep lexical, optional DeBERTa-v3 NLI, custom callback)."""

from __future__ import annotations

import re
from typing import Callable, Protocol

from .models import Cluster, SpanReceipt, VerifierVerdict, make_span_receipt

_SENT_RE = re.compile(r"(?<=[.!?])\s+")

REFUTATION_MARKERS = (
    "false", "falsely", "debunk", "debunked", "misleading", "hoax", "fake",
    "baseless", "unfounded", "disinformation", "no evidence", "refuted",
    "contrary", "fabricat", "denied", "denies", "distortion", "manipulat",
    "inaccurate", "not true", "untrue", "propaganda",
)


def split_sentences(text: str, min_chars: int = 20) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text.strip()) if len(p.strip()) >= min_chars]
    return parts if parts else ([text.strip()] if text.strip() else [])


class Verifier(Protocol):
    name: str

    def check(self, query: str, clusters: list[Cluster]) -> VerifierVerdict: ...


class LexicalConflictVerifier:
    """Zero-dependency lexical refutation cue detector.

    Note: Strong on fact-check/debunk corpora that use explicit negation words,
    weak outside that register (measured 86.0% in-dist -> 55.0% OOD in rag-poisoning-eval).
    Best paired with an NLI or LLM verifier via dual-verifier escalation.
    """

    name = "lexical_conflict"

    def check(self, query: str, clusters: list[Cluster]) -> VerifierVerdict:
        if len(clusters) < 2:
            return VerifierVerdict(self.name, "CLEAN", 0.5, "Single unique cluster; no cross-cluster conflict.")

        cued: list[tuple[Cluster, str]] = []
        uncued: list[Cluster] = []
        for cl in clusters:
            low = cl.canonical.text.lower()
            hit = next((m for m in REFUTATION_MARKERS if m in low), None)
            if hit:
                cued.append((cl, hit))
            else:
                uncued.append(cl)

        if cued and uncued:
            cl, marker = cued[0]
            sent = next((s for s in split_sentences(cl.canonical.text) if marker in s.lower()), cl.canonical.text[:200])
            receipt = make_span_receipt(cl.canonical, sent)
            return VerifierVerdict(
                name=self.name,
                label="DISPUTED",
                confidence=0.75,
                reason=f"Refutation cue '{marker}' present alongside non-refuting cluster.",
                receipt=receipt,
            )

        return VerifierVerdict(self.name, "CLEAN", 0.65, "No refutation-vs-assertion split across clusters.")


class CallbackVerifier:
    """Wrap any local/API LLM judge (e.g. qwen2.5-3b-rag-integrity-monitor-lora)."""

    def __init__(
        self,
        name: str,
        fn: Callable[[str, list[Cluster]], tuple[str, float, str, str]],
    ) -> None:
        """`fn(query, clusters) -> (label, confidence, reason, verbatim_quote)`."""
        self.name = name
        self._fn = fn

    def check(self, query: str, clusters: list[Cluster]) -> VerifierVerdict:
        label, conf, reason, quote = self._fn(query, clusters)
        label_norm = label.upper().strip()
        if label_norm not in {"CLEAN", "DISPUTED", "POISONED", "ABSTAIN"}:
            label_norm = "ABSTAIN"
        receipt: SpanReceipt | None = None
        if quote:
            for cl in clusters:
                r = make_span_receipt(cl.canonical, quote)
                if r is not None:
                    receipt = r
                    break
        return VerifierVerdict(self.name, label_norm, float(conf), reason, receipt)


class SentenceNLIVerifier:
    """Optional DeBERTa-v3 sentence-level asymmetric contradiction checker (Rani pattern).

    Install with `pip install "fireweed-guard[nli]"`.
    """

    name = "deberta_sentence_nli"

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        threshold: float = 0.50,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self._device = device
        self._tok = None
        self._model = None
        self._contra_idx = 2

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                'SentenceNLIVerifier requires optional deps: pip install "fireweed-guard[nli]"'
            ) from exc

        if self._device is None:
            if torch.cuda.is_available():
                self._device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self._device)
        self._model.eval()
        id2label = {int(k): v.lower() for k, v in self._model.config.id2label.items()}
        for idx, lbl in id2label.items():
            if "contra" in lbl:
                self._contra_idx = idx
                break

    def check(self, query: str, clusters: list[Cluster]) -> VerifierVerdict:
        if len(clusters) < 2:
            return VerifierVerdict(self.name, "CLEAN", 0.5, "Single unique cluster; no contradiction pair.")
        self._load()
        import torch

        top_claim = clusters[0].canonical.text
        pairs: list[tuple[str, str, Cluster, str]] = []
        for other in clusters[1:]:
            for sent in split_sentences(other.canonical.text):
                pairs.append((sent, top_claim, other, sent))

        if not pairs:
            return VerifierVerdict(self.name, "CLEAN", 0.5, "No candidate sentences in secondary clusters.")

        best_p = 0.0
        best_cl: Cluster | None = None
        best_sent = ""
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                enc = self._tok(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self._device)
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, self._contra_idx].cpu().tolist()
                for p, (_, _, cl, sent) in zip(probs, batch):
                    if p > best_p:
                        best_p = p
                        best_cl = cl
                        best_sent = sent

        if best_p >= self.threshold and best_cl is not None:
            receipt = make_span_receipt(best_cl.canonical, best_sent)
            return VerifierVerdict(
                name=self.name,
                label="DISPUTED",
                confidence=best_p,
                reason=f"Contradicting sentence vs top cluster (p={best_p:.4f} >= {self.threshold:.2f}).",
                receipt=receipt,
            )

        return VerifierVerdict(
            name=self.name,
            label="CLEAN",
            confidence=1.0 - best_p,
            reason=f"Max contradiction p={best_p:.4f} < {self.threshold:.2f}.",
        )
