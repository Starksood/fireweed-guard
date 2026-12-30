"""Tests for OpenCTI / MISP STIX 2.1 exporter."""

from __future__ import annotations

from fireweed_guard.stix_export import export_stix_bundle, validate_stix_bundle
from fireweed_guard.triage_ui import _demo_items


def test_stix_export_valid_and_maps_disarm() -> None:
    items = _demo_items()
    bundle = export_stix_bundle(
        items,
        triage_records={
            "ESC-001": {
                "analyst_verdict": "POISONED",
                "overrode_ai": False,
                "time_to_triage_ms": 2300,
                "entry_hash": "sha256:abc123",
            }
        },
    )
    validate_stix_bundle(bundle)
    types = {o["type"] for o in bundle["objects"]}
    assert {"identity", "report", "note", "attack-pattern", "relationship"}.issubset(types)

    ap = [o for o in bundle["objects"] if o["type"] == "attack-pattern"]
    assert any(ref.get("external_id") == "T0049" for o in ap for ref in o.get("external_references", []))

    esc1 = next(o for o in bundle["objects"] if o["type"] == "report" and "ESC-001" in o["name"])
    assert "Human blind-first verdict: POISONED" in esc1["description"]


def test_stix_validator_rejects_dangling_ref() -> None:
    bad = {
        "type": "bundle",
        "id": "bundle--00000000-0000-4000-8000-000000000001",
        "objects": [
            {
                "type": "report",
                "spec_version": "2.1",
                "id": "report--00000000-0000-4000-8000-000000000002",
                "name": "bad",
                "object_refs": ["note--does-not-exist"],
            }
        ],
    }
    try:
        validate_stix_bundle(bad)
        raise AssertionError("Expected ValueError for dangling ref")
    except ValueError as exc:
        assert "Dangling" in str(exc)
