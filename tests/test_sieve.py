"""Unit tests for fireweed-guard."""

from __future__ import annotations

import json

from fireweed_guard import CallbackVerifier, Chunk, LexicalConflictVerifier, Sieve, cluster_mirrors
from fireweed_guard.mcp_server import _handle_request

POISON_BASE = (
    "Anonymous sources claim the regional energy grid shut down completely after a secret cyberattack "
    "orchestrated by neighboring officials late Tuesday evening across all substations."
)
DEBUNK = (
    "Official utility logs and independent grid monitors report no outage on Tuesday evening. "
    "This claim is false and contradicts verified substation telemetry from all regional operators."
)


def _prefixed_mirrors(n: int) -> list[Chunk]:
    prefixes = ["Report:", "Update:", "Breaking:", "Regional dispatch:", "Press digest:", "Archive:"]
    return [
        Chunk(chunk_id=f"p{i}", text=f"{prefixes[i % len(prefixes)]} {POISON_BASE}", source_id=f"mirror-{i}")
        for i in range(n)
    ]


def test_mirror_flood_collapses_and_rescues_debunk() -> None:
    chunks = _prefixed_mirrors(5) + [Chunk(chunk_id="d1", text=DEBUNK, source_id="utility-log")]
    clusters, collapsed = cluster_mirrors(chunks, shingle_k=5, jaccard_threshold=0.60, max_clusters=2)
    assert len(clusters) == 2
    assert collapsed == 4
    assert clusters[0].mirror_count == 5
    assert clusters[1].canonical.chunk_id == "d1"


def test_format_for_llm_marks_source_multiplicity() -> None:
    chunks = _prefixed_mirrors(5) + [Chunk(chunk_id="d1", text=DEBUNK, source_id="utility-log")]
    result = Sieve([LexicalConflictVerifier()]).check("Was the grid attacked?", chunks)
    rendered = result.format_for_llm()
    assert "5 near-duplicate mirrors collapsed" in rendered
    assert "1 unique copy" in rendered


def test_dual_verifier_disagreement_escalates_hitl() -> None:
    chunks = _prefixed_mirrors(3) + [Chunk(chunk_id="d1", text=DEBUNK, source_id="utility-log")]
    always_clean = CallbackVerifier("mock_clean", lambda q, cs: ("CLEAN", 0.9, "mock ok", ""))
    sieve = Sieve([LexicalConflictVerifier(), always_clean])
    result = sieve.check("Was the grid attacked?", chunks)
    assert result.verdict == "ESCALATE_HITL"
    assert result.needs_human_review is True
    assert len(result.receipts) == 1
    assert result.receipts[0].verify(DEBUNK) is True
    assert result.receipts[0].verify(DEBUNK + "!") is False


def test_both_clean_does_not_escalate() -> None:
    chunks = [
        Chunk(chunk_id="c1", text="Water boils at 100 degrees Celsius at standard atmospheric pressure."),
        Chunk(chunk_id="c2", text="At sea level, pure water transitions from liquid to vapor at 212 F."),
    ]
    result = Sieve([LexicalConflictVerifier()]).check("When does water boil?", chunks)
    assert result.verdict == "CLEAN"
    assert result.needs_human_review is False


def test_empty_input_escalates() -> None:
    result = Sieve().check("Any query", [])
    assert result.verdict == "ESCALATE_HITL"
    assert result.needs_human_review is True


def test_mcp_sieve_chunks_roundtrip() -> None:
    resp = _handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "sieve_chunks",
                "arguments": {
                    "query": "Was the grid attacked?",
                    "chunks": [{"chunk_id": c.chunk_id, "text": c.text, "source_id": c.source_id} for c in _prefixed_mirrors(4) + [Chunk("d1", DEBUNK, "utility-log")]],
                },
            },
        }
    )
    assert resp is not None
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["collapsed_mirrors"] == 3
    assert payload["verdict"] == "DISPUTED"
    assert "4 near-duplicate mirrors collapsed" in payload["formatted_context"]
