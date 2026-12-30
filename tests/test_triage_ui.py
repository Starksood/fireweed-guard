"""Tests for the blind-first anti-anchoring HITL triage store."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fireweed_guard.triage_ui import TriageStore, _demo_items


def test_public_view_hides_ai_verdicts(tmp_path: Path) -> None:
    store = TriageStore(_demo_items(), tmp_path / "audit.jsonl")
    nxt = store.next_item()
    assert nxt is not None
    assert "verdict" not in nxt
    assert "verifier_verdicts" not in nxt
    assert "notes" not in nxt
    assert "clusters" in nxt
    assert "highlighted_spans" in nxt


def test_submit_reveals_ai_and_chains_hashes(tmp_path: Path) -> None:
    audit = tmp_path / "audit.jsonl"
    store = TriageStore(_demo_items(), audit)
    first = store.next_item()
    assert first is not None

    res1 = store.submit(first["item_id"], "POISONED", first["shown_at_ms"] - 1500, "clear mirror flood")
    assert "revealed_ai" in res1
    assert res1["entry"]["prev_hash"] == "sha256:genesis"
    assert res1["entry"]["entry_hash"].startswith("sha256:")
    assert res1["entry"]["time_to_triage_ms"] >= 1500

    second = store.next_item()
    assert second is not None and second["item_id"] != first["item_id"]
    res2 = store.submit(second["item_id"], "CLEAN", second["shown_at_ms"])
    assert res2["entry"]["prev_hash"] == res1["entry"]["entry_hash"]
    assert res2["entry"]["overrode_ai"] is True  # ESC-002 AI verdict was DISPUTED

    # Independently verify hash chain from disk.
    lines = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2
    for row in lines:
        saved = row["entry_hash"]
        body = {k: v for k, v in row.items() if k != "entry_hash"}
        recomputed = "sha256:" + hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        assert saved == recomputed
