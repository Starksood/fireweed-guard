"""Zero-dependency transparent OpenAI-compatible proxy for LM Studio / local LLMs.

Sits between your UI/agent and LM Studio without injecting any MCP tool schemas:
  Client -> fireweed-guard-proxy (127.0.0.1:1235) -> LM Studio (127.0.0.1:1234)

Automatically on every /v1/chat/completions turn:
  1. Drops heavy image_url payloads from OLD turns (keeps only the latest user image)
     so small vision models (e.g. MiniCPM V) don't overflow 4k-8k context or stall.
  2. Compacts older turns into a small session ledger of extracted facts/numbers so
     continuity survives sliding-window truncation.
  3. Checks non-streaming assistant replies for ungrounded multi-digit/dollar numbers
     not present anywhere in the session inputs and appends a clear warning banner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Matches dollar amounts ($19,750 / $33,100.50) and 3+ digit numbers (19,750 / 2025 / 1040).
_NUM_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d{4,}(?:\.\d+)?\b")
_IGNORE_NUMS = {"1040", "1099", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "2027"}


def _norm_num(token: str) -> str:
    return token.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")


def extract_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for m in _NUM_RE.findall(text or ""):
        n = _norm_num(m)
        if n and n not in _IGNORE_NUMS:
            nums.add(n)
    return nums


def extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return ""


def _strip_images(content: Any) -> Any:
    """Replace image_url blocks with a lightweight placeholder to save vision tokens."""
    if not isinstance(content, list):
        return content
    out: list[dict[str, Any]] = []
    replaced = 0
    for block in content:
        if isinstance(block, dict) and block.get("type") in {"image_url", "input_image"}:
            replaced += 1
        elif isinstance(block, dict):
            out.append(block)
    if replaced:
        out.insert(
            0,
            {
                "type": "text",
                "text": f"[{replaced} earlier screenshot(s) dropped to preserve context; extracted text retained below]",
            },
        )
    return out


class SessionLedger:
    """Minimal thread-safe local memory ledger keeping grounded text/numbers across turns."""

    def __init__(self, log_path: Path | None = None, max_facts: int = 24) -> None:
        self.log_path = log_path
        self.max_facts = max_facts
        self._lock = threading.Lock()
        self.known_numbers: set[str] = set()
        self.facts: list[str] = []

    def record_turn(self, role: str, text: str) -> None:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return
        with self._lock:
            self.known_numbers |= extract_numbers(cleaned)
            # Keep compact factual snippets containing numbers/dollars or key statements.
            if extract_numbers(cleaned) or role == "user":
                snippet = cleaned[:220]
                if snippet not in self.facts:
                    self.facts.append(snippet)
                    if len(self.facts) > self.max_facts:
                        self.facts = self.facts[-self.max_facts :]
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                rec = {
                    "ts": int(time.time()),
                    "role": role,
                    "sha256": "sha256:" + hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16],
                    "text": cleaned[:500],
                }
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    def render_compact(self, max_chars: int = 1200) -> str:
        with self._lock:
            if not self.facts:
                return ""
            lines: list[str] = []
            used = 0
            for fact in self.facts:
                line = f"- {fact}"
                if used + len(line) > max_chars:
                    break
                lines.append(line)
                used += len(line) + 1
            return "Fireweed session facts (grounded from earlier turns — do not invent numbers absent here):\n" + "\n".join(lines)

    def ungrounded_numbers(self, reply_text: str, current_context_text: str) -> list[str]:
        with self._lock:
            allowed = set(self.known_numbers) | extract_numbers(current_context_text)
        found: list[str] = []
        seen: set[str] = set()
        for raw in _NUM_RE.findall(reply_text or ""):
            norm = _norm_num(raw)
            if not norm or norm in _IGNORE_NUMS or norm in allowed or norm in seen:
                continue
            seen.add(norm)
            found.append(raw.strip())
        return found


def compact_messages(
    messages: list[dict[str, Any]],
    ledger: SessionLedger,
    *,
    keep_recent: int = 4,
    keep_images_in_last_user: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Prune old heavy images, keep recent turns, and inject compact ledger context.

    Returns `(compacted_messages, combined_user_text_for_grounding)`.
    """
    if not messages:
        return [], ""

    system_msgs: list[dict[str, Any]] = []
    non_system: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            system_msgs.append(dict(m))
        else:
            non_system.append(dict(m))

    # Index of the latest user message (where images are kept intact).
    last_user_idx = -1
    for i, m in enumerate(non_system):
        if m.get("role") == "user":
            last_user_idx = i

    # Record earlier (dropped) turns into the compact ledger before slicing them out.
    cutoff = max(0, len(non_system) - keep_recent)
    all_input_text_parts: list[str] = []
    for i, m in enumerate(non_system):
        txt = extract_text_from_content(m.get("content"))
        if m.get("role") == "user":
            all_input_text_parts.append(txt)
        if i < cutoff:
            ledger.record_turn(str(m.get("role", "user")), txt)
        elif m.get("role") == "user":
            ledger.record_turn("user", txt)

    kept: list[dict[str, Any]] = []
    for i in range(cutoff, len(non_system)):
        m = dict(non_system[i])
        if keep_images_in_last_user and i != last_user_idx:
            m["content"] = _strip_images(m.get("content"))
        elif not keep_images_in_last_user:
            m["content"] = _strip_images(m.get("content"))
        kept.append(m)

    ledger_block = ledger.render_compact()
    out: list[dict[str, Any]] = list(system_msgs)
    if ledger_block:
        out.append({"role": "system", "content": ledger_block})
    out.extend(kept)
    return out, "\n".join(all_input_text_parts)


def make_proxy_handler(
    upstream_base: str,
    ledger: SessionLedger,
    *,
    keep_recent: int = 4,
    check_numbers: bool = True,
) -> type[BaseHTTPRequestHandler]:
    upstream_base = upstream_base.rstrip("/")

    class ProxyHandler(BaseHTTPRequestHandler):
        def _forward_raw(self, method: str, body: bytes | None = None) -> None:
            url = f"{upstream_base}{self.path}"
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in {"host", "content-length", "connection"}
            }
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as exc:
                err_body = exc.read()
                self.send_response(exc.code)
                self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
            except Exception as exc:
                msg = json.dumps({"error": {"message": f"fireweed-guard-proxy upstream error: {exc}"}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = json.dumps(
                    {"ok": True, "upstream": upstream_base, "facts": len(ledger.facts)}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self._forward_raw("GET")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)

            if not self.path.startswith("/v1/chat/completions"):
                self._forward_raw("POST", raw_body)
                return

            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._forward_raw("POST", raw_body)
                return

            orig_messages = payload.get("messages")
            if not isinstance(orig_messages, list):
                self._forward_raw("POST", raw_body)
                return

            compacted, context_text = compact_messages(orig_messages, ledger, keep_recent=keep_recent)
            payload["messages"] = compacted
            is_stream = bool(payload.get("stream"))
            out_body = json.dumps(payload).encode("utf-8")

            url = f"{upstream_base}{self.path}"
            headers = {
                "Content-Type": "application/json",
                "Accept": self.headers.get("Accept", "application/json"),
            }
            if "Authorization" in self.headers:
                headers["Authorization"] = self.headers["Authorization"]

            req = urllib.request.Request(url, data=out_body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    if is_stream:
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.headers.get("Content-Type", "text/event-stream"))
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        collected: list[str] = []
                        while True:
                            chunk = resp.readline()
                            if not chunk:
                                break
                            line = chunk.decode("utf-8", "replace").strip()
                            if line.startswith("data:") and line != "data: [DONE]":
                                try:
                                    evt = json.loads(line[5:].strip())
                                    delta = evt.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                    if delta:
                                        collected.append(delta)
                                except Exception:
                                    pass
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        if collected:
                            ledger.record_turn("assistant", "".join(collected))
                        return

                    raw_resp = resp.read()
                    if check_numbers:
                        try:
                            resp_obj = json.loads(raw_resp.decode("utf-8"))
                            choice = resp_obj.get("choices", [{}])[0]
                            msg = choice.get("message", {})
                            reply_text = str(msg.get("content", ""))
                            bad_nums = ledger.ungrounded_numbers(reply_text, context_text)
                            if bad_nums:
                                warn = (
                                    "\n\n[fireweed-proxy warning: ungrounded number(s) not seen in session input: "
                                    + ", ".join(bad_nums)
                                    + "]"
                                )
                                msg["content"] = reply_text + warn
                                raw_resp = json.dumps(resp_obj).encode("utf-8")
                            # Store reply ONLY after grounding check so invented numbers never enter known_numbers.
                            if not bad_nums:
                                ledger.record_turn("assistant", reply_text)
                        except Exception:
                            pass

                    self.send_response(resp.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_resp)))
                    self.end_headers()
                    self.wfile.write(raw_resp)
            except urllib.error.HTTPError as exc:
                err_body = exc.read()
                self.send_response(exc.code)
                self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
            except Exception as exc:
                msg = json.dumps({"error": {"message": f"fireweed-guard-proxy error: {exc}"}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ProxyHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Transparent Fireweed proxy for LM Studio / OpenAI-compatible local LLMs")
    parser.add_argument("--upstream", default="http://127.0.0.1:1234", help="Upstream LM Studio base URL")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost)")
    parser.add_argument("--port", type=int, default=1235, help="Proxy listen port")
    parser.add_argument("--keep-recent", type=int, default=4, help="Recent non-system messages to keep verbatim")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path.home() / ".fireweed" / "proxy" / "session.jsonl",
        help="Local JSONL session ledger path",
    )
    parser.add_argument("--no-number-check", action="store_true", help="Disable ungrounded number warning banner")
    args = parser.parse_args()

    ledger = SessionLedger(log_path=args.ledger)
    handler = make_proxy_handler(
        args.upstream,
        ledger,
        keep_recent=args.keep_recent,
        check_numbers=not args.no_number_check,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"fireweed-guard-proxy listening on http://{args.host}:{args.port}/v1 -> {args.upstream}/v1 (keep_recent={args.keep_recent})")
    print(f"Session ledger: {args.ledger}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
