"""Tests for transparent fireweed-guard-proxy."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fireweed_guard.proxy import SessionLedger, compact_messages, make_proxy_handler


def test_compact_messages_drops_old_images_and_keeps_latest() -> None:
    ledger = SessionLedger()
    msgs = [
        {"role": "system", "content": "You are a helpful tax study assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Screenshot 1: Single deduction is $19,750"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLDIMG"}},
            ],
        },
        {"role": "assistant", "content": "Noted: Single standard deduction is $19,750."},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Reply 2"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this new screenshot"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,NEWIMG"}},
            ],
        },
    ]
    compacted, ctx = compact_messages(msgs, ledger, keep_recent=4)
    # System + injected ledger + last 4 turns
    assert compacted[0]["role"] == "system"
    assert any("19,750" in str(m.get("content")) for m in compacted if m["role"] == "system")

    raw_json = json.dumps(compacted)
    assert "OLDIMG" not in raw_json
    assert "NEWIMG" in raw_json
    assert "19,750" in ctx


def test_ungrounded_number_warning_and_no_poisoning() -> None:
    ledger = SessionLedger()
    ledger.record_turn("user", "Standard deduction Single is $19,750 and Married is $34,700.")
    assert ledger.ungrounded_numbers("Your deduction is $19,750.", "") == []
    bad = ledger.ungrounded_numbers("Your deduction is $99,876.", "")
    assert "$99,876" in bad


def test_proxy_end_to_end_roundtrip(tmp_path: Path) -> None:
    seen_payloads: list[dict] = []

    class FakeLMStudio(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            reply = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Grounded $19,750 vs invented $88,888.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args) -> None:
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeLMStudio)
    up_port = upstream.server_address[1]
    t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
    t_up.start()

    ledger = SessionLedger(log_path=tmp_path / "session.jsonl")
    proxy = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_proxy_handler(f"http://127.0.0.1:{up_port}", ledger, keep_recent=2),
    )
    px_port = proxy.server_address[1]
    t_px = threading.Thread(target=proxy.serve_forever, daemon=True)
    t_px.start()

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "test-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Deduction is $19,750"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLD"}},
                            ],
                        },
                        {"role": "assistant", "content": "Got it."},
                        {"role": "user", "content": "Repeat deduction"},
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            out = json.loads(resp.read().decode("utf-8"))

        content = out["choices"][0]["message"]["content"]
        assert "fireweed-proxy warning" in content
        assert "$88,888" in content
        assert "19,750" not in content.split("warning")[1]
        assert "OLD" not in json.dumps(seen_payloads[0])
        # Invented number must NOT enter known_numbers!
        assert "88888" not in ledger.known_numbers
        assert (tmp_path / "session.jsonl").exists()
    finally:
        proxy.shutdown()
        upstream.shutdown()
