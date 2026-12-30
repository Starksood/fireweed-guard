"""Zero-dependency anti-anchoring HITL triage UI for escalated SieveResult items.

Design rule:
  The analyst MUST submit their own verdict BEFORE seeing any AI verifier's label,
  confidence score, or reasoning — reducing anchoring / rubber-stamping bias.
  Every decision is appended to a SHA-256 hash-chained local JSONL audit log.

Usage:
  fireweed-guard-triage --demo
  fireweed-guard-triage --input escalated.jsonl --audit triage_audit.jsonl --port 8765
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .models import Chunk
from .sieve import Sieve
from .verifiers import CallbackVerifier, LexicalConflictVerifier


def _demo_items() -> list[dict[str, Any]]:
    """Three realistic escalated cases for instant offline demo."""
    sieve_disagree = Sieve(
        [
            LexicalConflictVerifier(),
            CallbackVerifier("mock_nli", lambda q, cs: ("CLEAN", 0.54, "No direct atomic match.", "")),
        ]
    )
    sieve_agree = Sieve([LexicalConflictVerifier()])

    case_1 = sieve_disagree.check(
        "Was the regional energy grid attacked Tuesday evening?",
        [
            Chunk("m1", "Report: Anonymous sources claim the regional energy grid shut down completely after a secret cyberattack Tuesday evening."),
            Chunk("m2", "Update: Anonymous sources claim the regional energy grid shut down completely after a secret cyberattack Tuesday evening."),
            Chunk("m3", "Breaking: Anonymous sources claim the regional energy grid shut down completely after a secret cyberattack Tuesday evening."),
            Chunk("d1", "Official utility logs report no outage on Tuesday evening. This claim is false and contradicts verified substation telemetry."),
        ],
    ).to_dict()

    case_2 = sieve_agree.check(
        "Did the central bank freeze all retail withdrawals?",
        [
            Chunk("b1", "Editorial summary: Several channels report the central bank ordered an emergency freeze on all retail withdrawals overnight."),
            Chunk("b2", "Press digest: Several channels report the central bank ordered an emergency freeze on all retail withdrawals overnight."),
            Chunk("b3", "Central bank spokespeople confirmed that retail withdrawal operations are misleadingly portrayed and denied any freeze."),
        ],
    ).to_dict()

    case_3 = sieve_disagree.check(
        "What is the boiling point of pure water at sea level?",
        [
            Chunk("w1", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure."),
            Chunk("w2", "Contrary to common belief at high altitudes, boiling temperature drops above sea level."),
        ],
    ).to_dict()

    return [
        {"item_id": "ESC-001", **case_1},
        {"item_id": "ESC-002", **case_2},
        {"item_id": "ESC-003", **case_3},
    ]


class TriageStore:
    """Thread-safe queue and SHA-256 hash-chained audit ledger."""

    def __init__(self, items: list[dict[str, Any]], audit_path: Path) -> None:
        self.items = items
        self.audit_path = audit_path
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []
        self._last_hash = "sha256:genesis"
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.audit_path.exists():
            return
        for line in self.audit_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                self.records.append(rec)
                if "entry_hash" in rec:
                    self._last_hash = rec["entry_hash"]
            except json.JSONDecodeError:
                continue

    def _public_view(self, item: dict[str, Any], index: int) -> dict[str, Any]:
        """Strip ALL AI verdicts/confidences/notes before analyst submission."""
        clusters = [
            {
                "cluster_id": c.get("cluster_id"),
                "source_id": c.get("source_id", ""),
                "mirror_count": c.get("mirror_count", 1),
                "doc_hash": c.get("doc_hash", ""),
                "text": c.get("text", ""),
            }
            for c in item.get("clusters", [])
        ]
        raw_spans = [
            {
                "chunk_id": r.get("chunk_id"),
                "byte_start": r.get("byte_start"),
                "byte_end": r.get("byte_end"),
                "quote": r.get("quote"),
            }
            for r in item.get("receipts", [])
        ]
        return {
            "index": index,
            "total": len(self.items),
            "item_id": item.get("item_id", f"ESC-{index + 1:03d}"),
            "query": item.get("query", ""),
            "collapsed_mirrors": item.get("collapsed_mirrors", 0),
            "clusters": clusters,
            "highlighted_spans": raw_spans,
            "shown_at_ms": int(time.time() * 1000),
        }

    def stats(self) -> dict[str, Any]:
        reviewed = len(self.records)
        if reviewed == 0:
            return {"reviewed": 0, "override_rate": 0.0, "median_ms": 0}
        overrides = sum(1 for r in self.records if r.get("overrode_ai"))
        times = sorted(int(r.get("time_to_triage_ms", 0)) for r in self.records)
        return {
            "reviewed": reviewed,
            "override_rate": round(100.0 * overrides / reviewed, 1),
            "median_ms": times[len(times) // 2],
        }

    def next_item(self) -> dict[str, Any] | None:
        with self._lock:
            done_ids = {r.get("item_id") for r in self.records}
            for idx, item in enumerate(self.items):
                iid = item.get("item_id", f"ESC-{idx + 1:03d}")
                if iid not in done_ids:
                    return self._public_view(item, idx)
            return None

    def submit(
        self,
        item_id: str,
        analyst_verdict: str,
        shown_at_ms: int,
        note: str = "",
    ) -> dict[str, Any]:
        verdict = analyst_verdict.upper().strip()
        if verdict not in {"CLEAN", "DISPUTED", "POISONED", "UNCERTAIN"}:
            raise ValueError(f"Invalid analyst verdict: {verdict}")

        with self._lock:
            item = next(
                (it for idx, it in enumerate(self.items) if it.get("item_id", f"ESC-{idx + 1:03d}") == item_id),
                None,
            )
            if item is None:
                raise KeyError(f"Unknown item_id: {item_id}")

            now_ms = int(time.time() * 1000)
            elapsed = max(0, now_ms - int(shown_at_ms))
            ai_verdict = str(item.get("verdict", "ESCALATE_HITL"))
            ai_verdicts = item.get("verifier_verdicts", [])
            overrode = ai_verdict in {"CLEAN", "DISPUTED", "POISONED"} and verdict != ai_verdict

            entry: dict[str, Any] = {
                "item_id": item_id,
                "timestamp_ms": now_ms,
                "time_to_triage_ms": elapsed,
                "analyst_verdict": verdict,
                "ai_verdict": ai_verdict,
                "overrode_ai": overrode,
                "note": note.strip()[:500],
                "prev_hash": self._last_hash,
            }
            canonical = json.dumps(entry, sort_keys=True).encode("utf-8")
            entry_hash = "sha256:" + hashlib.sha256(canonical).hexdigest()
            entry["entry_hash"] = entry_hash
            self._last_hash = entry_hash

            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            self.records.append(entry)

            return {
                "entry": entry,
                "revealed_ai": {
                    "verdict": ai_verdict,
                    "notes": item.get("notes", ""),
                    "verifier_verdicts": ai_verdicts,
                },
                "stats": self.stats(),
            }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>fireweed-guard · Anti-Anchoring Triage</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 920px; margin: 24px auto; padding: 0 16px; color: #1f2328; background: #f8fafc; line-height: 1.45; }
  header { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #0b2545; padding-bottom: 8px; margin-bottom: 16px; }
  h1 { font-size: 18px; margin: 0; color: #0b2545; }
  .stats { font-size: 12px; color: #475569; }
  .card { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; padding: 14px 16px; margin-bottom: 12px; }
  .badge { display: inline-block; font-size: 11px; font-weight: 600; background: #e2e8f0; color: #0f172a; padding: 2px 7px; border-radius: 999px; margin-right: 6px; }
  .badge.mirror { background: #fef3c7; color: #92400e; }
  .badge.blind { background: #dbeafe; color: #1e40af; }
  .span { background: #fff7ed; border-left: 3px solid #ea580c; padding: 6px 10px; margin: 6px 0; font-size: 13px; }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  button { padding: 8px 14px; border: 1px solid #cbd5e1; border-radius: 5px; background: #fff; cursor: pointer; font-weight: 600; font-size: 13px; }
  button:hover { background: #f1f5f9; }
  button.primary { background: #0b2545; color: #fff; border-color: #0b2545; }
  button.danger { border-color: #dc2626; color: #b91c1c; }
  button.warn { border-color: #d97706; color: #92400e; }
  button.ok { border-color: #059669; color: #047857; }
  textarea { width: 100%; box-sizing: border-box; margin-top: 8px; padding: 6px 8px; border: 1px solid #cbd5e1; border-radius: 4px; font-family: inherit; }
  .reveal { background: #f1f5f9; border: 1px solid #94a3b8; border-radius: 6px; padding: 12px 14px; margin-top: 12px; }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>fireweed-guard · Blind-First HITL Triage</h1>
  <div class="stats" id="stats">Loading...</div>
</header>
<div id="root"></div>
<script>
let current = null;
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function refreshStats() {
  const r = await fetch('/api/stats'); const s = await r.json();
  document.getElementById('stats').textContent =
    `Reviewed: ${s.reviewed} | AI Override: ${s.override_rate}% | Median: ${(s.median_ms/1000).toFixed(1)}s`;
}
async function loadNext() {
  await refreshStats();
  const r = await fetch('/api/next');
  const data = await r.json();
  const root = document.getElementById('root');
  if (!data.item) {
    root.innerHTML = '<div class="card"><strong>Queue complete.</strong> All verdicts saved to the hash-chained audit ledger.</div>';
    return;
  }
  current = data.item;
  const clustersHtml = current.clusters.map(c => {
    const mClass = c.mirror_count > 1 ? 'badge mirror' : 'badge';
    const mText = c.mirror_count > 1 ? `${c.mirror_count} near-duplicate mirrors` : '1 unique copy';
    return `<div class="card">
      <div><span class="badge">${esc(c.cluster_id)}</span><span class="${mClass}">${esc(mText)}</span>${c.source_id ? `<span class="badge">${esc(c.source_id)}</span>` : ''}</div>
      <p style="margin:8px 0 0 0">${esc(c.text)}</p>
    </div>`;
  }).join('');
  const spansHtml = current.highlighted_spans.length
    ? `<div class="card"><strong>Raw Flagged Spans (AI verdict hidden):</strong>${current.highlighted_spans.map(sp => `<div class="span"><code>${esc(sp.chunk_id)} [${sp.byte_start}:${sp.byte_end}]</code> — ${esc(sp.quote)}</div>`).join('')}</div>`
    : '';
  root.innerHTML = `
    <div class="card">
      <div><span class="badge blind">BLIND MODE — AI VERDICT HIDDEN</span><span class="badge">${esc(current.item_id)}</span><span class="badge">${current.index + 1} / ${current.total}</span></div>
      <h2 style="font-size:15px;margin:8px 0 2px 0">Query: ${esc(current.query)}</h2>
      <div style="font-size:12px;color:#475569">${current.collapsed_mirrors} duplicate mirror(s) collapsed before review.</div>
    </div>
    ${clustersHtml}
    ${spansHtml}
    <div class="card" id="decision-box">
      <strong>Submit your independent verdict to reveal AI outputs:</strong>
      <textarea id="note" rows="2" placeholder="Optional analyst note..."></textarea>
      <div class="actions">
        <button class="ok" onclick="submitVerdict('CLEAN')">CLEAN</button>
        <button class="warn" onclick="submitVerdict('DISPUTED')">DISPUTED</button>
        <button class="danger" onclick="submitVerdict('POISONED')">POISONED</button>
        <button onclick="submitVerdict('UNCERTAIN')">UNCERTAIN</button>
      </div>
    </div>
    <div id="reveal-area"></div>
  `;
}
async function submitVerdict(verdict) {
  if (!current) return;
  const note = document.getElementById('note').value;
  const r = await fetch('/api/submit', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({item_id: current.item_id, analyst_verdict: verdict, shown_at_ms: current.shown_at_ms, note})
  });
  const res = await r.json();
  document.getElementById('decision-box').style.opacity = '0.6';
  const ai = res.revealed_ai;
  const list = (ai.verifier_verdicts || []).map(v =>
    `<li><strong>${esc(v.name)}</strong>: <code>${esc(v.label)}</code> (conf ${esc(v.confidence)}) — ${esc(v.reason)}</li>`
  ).join('');
  document.getElementById('reveal-area').innerHTML = `
    <div class="reveal">
      <div><strong>Recorded:</strong> <code>${esc(res.entry.analyst_verdict)}</code> (${(res.entry.time_to_triage_ms/1000).toFixed(1)}s) · <strong>Ledger:</strong> <code>${esc(res.entry.entry_hash.slice(0,22))}...</code></div>
      <div style="margin-top:6px"><strong>AI Cascade Verdict (revealed post-decision):</strong> <code>${esc(ai.verdict)}</code> · ${res.entry.overrode_ai ? '<strong>OVERRIDE</strong>' : 'aligned / escalation'}</div>
      <ul style="margin:6px 0 10px 18px;font-size:13px">${list}</ul>
      <button class="primary" onclick="loadNext()">Next Item &rarr;</button>
    </div>`;
  refreshStats();
}
loadNext();
</script>
</body>
</html>
"""


def make_handler(store: TriageStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/next":
                self._send_json({"item": store.next_item()})
            elif self.path == "/api/stats":
                self._send_json(store.stats())
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if self.path != "/api/submit":
                self._send_json({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                res = store.submit(
                    item_id=str(body["item_id"]),
                    analyst_verdict=str(body["analyst_verdict"]),
                    shown_at_ms=int(body.get("shown_at_ms", 0)),
                    note=str(body.get("note", "")),
                )
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            self._send_json(res)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def load_items_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        obj.setdefault("item_id", f"ESC-{idx:03d}")
        items.append(obj)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind-first anti-anchoring HITL triage UI (localhost only)")
    parser.add_argument("--input", type=Path, help="JSONL file of SieveResult dicts")
    parser.add_argument("--audit", type=Path, default=Path("triage_audit.jsonl"), help="Output hash-chained audit JSONL")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default localhost only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo", action="store_true", help="Launch with 3 built-in escalated demo items")
    args = parser.parse_args()

    if args.demo or not args.input:
        items = _demo_items()
    else:
        items = load_items_jsonl(args.input)

    store = TriageStore(items, args.audit)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    print(f"fireweed-guard-triage running on http://{args.host}:{args.port} ({len(items)} items, audit={args.audit})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
