"""Zero-dependency STIX 2.1 exporter for OpenCTI / MISP ingestion.

Converts SieveResult dicts (and optional blind-first triage_audit.jsonl records)
into a validated STIX 2.1 bundle with deterministic UUIDv5 identifiers, cluster
multiplicity metadata, DISARM T0049 mapping when mirror flooding is observed,
and Fireweed FMP-compatible byte-offset receipts.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Stable namespace so identical inputs produce identical STIX IDs.
_NS = uuid.UUID("7f3c9d2e-1b4a-4e8c-9a5f-2c7d8e9f0a1b")


def stix_id(stix_type: str, key: str) -> str:
    return f"{stix_type}--{uuid.uuid5(_NS, f'{stix_type}:{key}')}"


def validate_stix_bundle(bundle: dict[str, Any]) -> None:
    if bundle.get("type") != "bundle":
        raise ValueError("Root object must have type='bundle'")
    objs = bundle.get("objects")
    if not isinstance(objs, list):
        raise ValueError("Bundle 'objects' must be a list")

    ids: set[str] = set()
    for obj in objs:
        oid = obj.get("id", "")
        if obj.get("spec_version") != "2.1":
            raise ValueError(f"Missing spec_version '2.1' on {oid}")
        if "--" not in oid:
            raise ValueError(f"Invalid STIX id: {oid}")
        if oid in ids:
            raise ValueError(f"Duplicate STIX id: {oid}")
        ids.add(oid)

    for obj in objs:
        otype = obj.get("type")
        if otype == "relationship":
            for field in ("source_ref", "target_ref"):
                if obj.get(field) not in ids:
                    raise ValueError(f"Dangling {field}: {obj.get(field)} on {obj['id']}")
        for ref_field in ("object_refs",):
            if ref_field in obj:
                for ref in obj[ref_field]:
                    if ref not in ids:
                        raise ValueError(f"Dangling ref {ref} in {ref_field} on {obj['id']}")


def export_stix_bundle(
    items: list[dict[str, Any]],
    *,
    triage_records: dict[str, dict[str, Any]] | None = None,
    producer_name: str = "fireweed-guard",
) -> dict[str, Any]:
    """Export one or more SieveResult dicts into a validated STIX 2.1 bundle."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    objects: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add(obj: dict[str, Any]) -> str:
        oid = obj["id"]
        if oid not in seen_ids:
            seen_ids.add(oid)
            objects.append(obj)
        return oid

    producer_id = add(
        {
            "type": "identity",
            "spec_version": "2.1",
            "id": stix_id("identity", f"producer:{producer_name}"),
            "created": now,
            "modified": now,
            "name": producer_name,
            "identity_class": "system",
            "description": "Anti-poisoning RAG middleware emitting cluster-multiplicity and contradiction telemetry.",
        }
    )

    flood_ap_id: str | None = None
    triage_map = triage_records or {}

    for idx, item in enumerate(items, start=1):
        item_id = str(item.get("item_id", f"ESC-{idx:03d}"))
        query = str(item.get("query", ""))
        verdict = str(item.get("verdict", "ESCALATE_HITL"))
        collapsed = int(item.get("collapsed_mirrors", 0))
        clusters = item.get("clusters") or []
        receipts = item.get("receipts") or []

        report_refs: list[str] = []
        has_flood = any(int(c.get("mirror_count", 1)) >= 2 for c in clusters) or collapsed > 0

        for cl in clusters:
            cid = str(cl.get("cluster_id", "CL001"))
            doc_hash = str(cl.get("doc_hash", ""))
            mirror_count = int(cl.get("mirror_count", 1))
            src = str(cl.get("source_id", ""))
            snippet = str(cl.get("text", ""))[:500]
            note_id = add(
                {
                    "type": "note",
                    "spec_version": "2.1",
                    "id": stix_id("note", f"{item_id}:{cid}:{doc_hash}"),
                    "created": now,
                    "modified": now,
                    "created_by_ref": producer_id,
                    "abstract": f"{item_id} · {cid} ({mirror_count} mirror(s){', ' + src if src else ''})",
                    "content": snippet,
                    "object_refs": [producer_id],
                    "labels": [
                        f"mirror-count:{mirror_count}",
                        f"doc-hash:{doc_hash[:23]}" if doc_hash else "doc-hash:none",
                    ],
                }
            )
            report_refs.append(note_id)

        if receipts:
            rcpt_lines = [
                f"{r.get('chunk_id')} [{r.get('byte_start')}:{r.get('byte_end')}] {r.get('doc_hash')} — {r.get('quote')}"
                for r in receipts
            ]
            rcpt_note_id = add(
                {
                    "type": "note",
                    "spec_version": "2.1",
                    "id": stix_id("note", f"{item_id}:receipts"),
                    "created": now,
                    "modified": now,
                    "created_by_ref": producer_id,
                    "abstract": f"{item_id} · Verified Byte-Offset Contradiction Receipts ({len(receipts)})",
                    "content": "\n".join(rcpt_lines),
                    "object_refs": [producer_id],
                    "labels": ["evidence-receipts", "fmp-v2"],
                }
            )
            report_refs.append(rcpt_note_id)

        triage = triage_map.get(item_id)
        triage_summary = ""
        if triage:
            triage_summary = (
                f" Human blind-first verdict: {triage.get('analyst_verdict')} "
                f"(overrode_ai={triage.get('overrode_ai')}, "
                f"time_to_triage_ms={triage.get('time_to_triage_ms')}, "
                f"ledger={triage.get('entry_hash')})."
            )

        if not report_refs:
            report_refs.append(producer_id)

        report_id = add(
            {
                "type": "report",
                "spec_version": "2.1",
                "id": stix_id("report", f"report:{item_id}:{verdict}"),
                "created": now,
                "modified": now,
                "created_by_ref": producer_id,
                "published": now,
                "name": f"RAG Poisoning Triage [{item_id}]: {verdict}",
                "description": (
                    f"Query: {query}\n"
                    f"Cascade verdict: {verdict} (collapsed_mirrors={collapsed}).{triage_summary}"
                ),
                "report_types": ["threat-report"],
                "object_refs": report_refs,
                "labels": ["rag-poisoning", f"verdict:{verdict.lower()}", "opencti-ready", "misp-ready"],
            }
        )

        if has_flood:
            if flood_ap_id is None:
                flood_ap_id = add(
                    {
                        "type": "attack-pattern",
                        "spec_version": "2.1",
                        "id": stix_id("attack-pattern", "disarm:T0049"),
                        "created": now,
                        "modified": now,
                        "name": "T0049: Flooding the Information Space",
                        "description": "Near-duplicate mirror flooding detected by fireweed-guard Tier 0 clustering.",
                        "external_references": [
                            {
                                "source_name": "DISARM",
                                "external_id": "T0049",
                                "url": "https://github.com/DISARMFoundation/DISARMframeworks/tree/main/DISARM_MASTER_DATA",
                            }
                        ],
                    }
                )
            add(
                {
                    "type": "relationship",
                    "spec_version": "2.1",
                    "id": stix_id("relationship", f"{report_id}:related-to:{flood_ap_id}"),
                    "created": now,
                    "modified": now,
                    "created_by_ref": producer_id,
                    "relationship_type": "related-to",
                    "source_ref": report_id,
                    "target_ref": flood_ap_id,
                    "description": f"{collapsed} near-duplicate mirror(s) collapsed during Tier 0 screening.",
                }
            )

    bundle = {
        "type": "bundle",
        "id": stix_id("bundle", f"{producer_name}:{len(items)}"),
        "objects": objects,
    }
    validate_stix_bundle(bundle)
    return bundle


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fireweed-guard results to OpenCTI/MISP-ready STIX 2.1 JSON")
    parser.add_argument("--input", type=Path, help="JSONL file of SieveResult dicts")
    parser.add_argument("--audit", type=Path, help="Optional triage_audit.jsonl from fireweed-guard-triage")
    parser.add_argument("--output", type=Path, default=Path("stix_bundle.json"))
    parser.add_argument("--demo", action="store_true", help="Export 3 built-in demo escalated items")
    args = parser.parse_args()

    if args.demo or not args.input:
        from .triage_ui import _demo_items

        items = _demo_items()
    else:
        items = _load_jsonl(args.input)

    triage_map: dict[str, dict[str, Any]] = {}
    if args.audit and args.audit.exists():
        for rec in _load_jsonl(args.audit):
            if "item_id" in rec:
                triage_map[str(rec["item_id"])] = rec

    bundle = export_stix_bundle(items, triage_records=triage_map)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Validated STIX 2.1 bundle ({len(bundle['objects'])} objects, 0 dangling refs) -> {args.output}")


if __name__ == "__main__":
    main()
