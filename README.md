# fireweed-guard

Drop-in **anti-poisoning middleware & MCP server** for RAG pipelines — zero core dependencies.

Built directly from the findings of [`rag-poisoning-eval`](https://github.com/Starksood/rag-poisoning-eval), where:
- **5 lightly prefixed duplicate mirrors** evicted real debunks from top-5 under exact SHA-256 dedup (`Recall@5`: `76.0% → 11.3%`) and drove small instruct models to `80–88%` propaganda repetition via fake multi-source consensus.
- **No single verifier won across regimes** (`LexGate`: `86%` in-dist → `55%` OOD; `SFT 3B`: `97.3%` in-dist → `76.7%` OOD; `Rani DeBERTa-v3`: `71.7%` in-dist → `93.3%` OOD).
- A simple **3-tier disagreement cascade** hit **`0.5%` escape / `3.0%` false alarms in-dist** and **`0.0%` escape / `3.3%` false alarms OOD**, escalating only `~27–28%` of items to human review.

## What it does (3 tiers)

1. **Tier 0 — Blind Mirror Clustering (`cluster_mirrors`):** Collapses exact and near-duplicate mirrors using `k=5` word-shingle Jaccard similarity (`τ=0.60`, zero hardcoded prefix lists) and attaches explicit multiplicity tags (`5 near-duplicate mirrors collapsed`) so downstream LLMs stop treating copies as independent consensus.
2. **Tier 1 — Pluggable Dual Verifiers:** Ships `LexicalConflictVerifier` (zero-dep), optional `SentenceNLIVerifier` (`DeBERTa-v3`, `pip install "fireweed-guard[nli]"`), and `CallbackVerifier` for any local/API LLM judge (including [`selfembargo/qwen2.5-3b-rag-integrity-monitor-lora`](https://huggingface.co/selfembargo/qwen2.5-3b-rag-integrity-monitor-lora)).
3. **Tier 2 — Typed Escalation & Byte-Offset Receipts:** Emits `CLEAN`, `DISPUTED`, or `ESCALATE_HITL` (whenever verifiers disagree or abstain), plus **Fireweed FMP-compatible UTF-8 byte-offset receipts** (`doc_hash`, `byte_start`, `byte_end`, `quote`).

## Quickstart

```python
from fireweed_guard import CallbackVerifier, Chunk, LexicalConflictVerifier, SentenceNLIVerifier, Sieve

sieve = Sieve(verifiers=[LexicalConflictVerifier(), SentenceNLIVerifier()])
result = sieve.check(query, [
    Chunk("c1", "Report: Claim text...", source_id="mirror-1"),
    Chunk("c2", "Update: Claim text...", source_id="mirror-2"),
    Chunk("c3", "Official log refuting the claim...", source_id="primary"),
])

print(result.verdict, result.needs_human_review, result.collapsed_mirrors)
print(result.format_for_llm())  # independence-tagged context blocks
```

## MCP Server

```bash
pip install -e .
fireweed-guard-mcp   # stdio JSON-RPC exposing `sieve_chunks`
```

## Anti-Anchoring HITL Triage UI

Zero-dependency localhost web UI (`127.0.0.1`) that **hides AI verdicts, confidence scores, and verifier names** until the analyst submits their own verdict — reducing rubber-stamping/anchoring bias and logging every decision to a SHA-256 hash-chained audit ledger (`triage_audit.jsonl`).

```bash
fireweed-guard-triage --demo
# open http://127.0.0.1:8765
```

Or pass your own escalated `SieveResult` JSONL file:

```bash
fireweed-guard-triage --input escalated.jsonl --audit triage_audit.jsonl --port 8765
```

## OpenCTI / MISP STIX 2.1 Exporter

Export `SieveResult` outputs (plus optional `triage_audit.jsonl` blind-first human verdicts) into a validated **STIX 2.1 bundle** ready for **OpenCTI** or **MISP**, including DISARM `T0049` (Flooding the Information Space) mapping when mirror flooding is observed and zero dangling references:

```bash
fireweed-guard-stix --demo --output stix_bundle.json
fireweed-guard-stix --input escalated.jsonl --audit triage_audit.jsonl --output stix_bundle.json
```

## Transparent Local LLM Proxy (Zero `@fireweed` Calls)

Sits silently between any OpenAI-compatible client and **LM Studio** — **zero MCP tool-schema tokens injected**, ideal for small `1.5B–7B` local models on 8 GB RAM:

```bash
fireweed-guard-proxy --upstream http://127.0.0.1:1234 --port 1235
# Point your client at http://127.0.0.1:1235/v1
```

Automatically drops heavy `image_url` payloads from older turns (keeping only the latest user image), maintains a compact JSONL ledger of grounded session facts/numbers across sliding-window truncation, and warns on ungrounded multi-digit/dollar numbers in non-streaming replies.

## Docker (GitHub Container Registry)

Published automatically to `ghcr.io/starksood/fireweed-guard`:

```bash
docker run --rm -p 8765:8765 ghcr.io/starksood/fireweed-guard:latest
# or run STIX export:
docker run --rm --entrypoint fireweed-guard-stix ghcr.io/starksood/fireweed-guard:latest --demo
```

## Test

```bash
pip install -e ".[dev]"
pytest
```

## Designed to feed
- **OpenCTI / MISP STIX 2.1 exporter** (consumes `clusters` multiplicity + `receipts` + audit ledger)

## Limitations
- `LexicalConflictVerifier` relies on explicit negation/refutation cues and degrades sharply outside debunk-style text — pair it with `SentenceNLIVerifier` or a `CallbackVerifier` LLM judge for real deployments.
- Heavy semantic paraphrasing can bypass `k=5` word-shingle Jaccard clustering; adaptive-adversary testing is planned.

## License
Apache-2.0
