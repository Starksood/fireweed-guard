"""Zero-dependency stdio JSON-RPC MCP server exposing `sieve_chunks`."""

from __future__ import annotations

import json
import sys
from typing import Any

from .models import Chunk
from .sieve import Sieve
from .verifiers import LexicalConflictVerifier

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "sieve_chunks",
        "description": (
            "Collapse near-duplicate mirror floods, detect cross-cluster conflicts, "
            "emit byte-offset contradicting receipts, and return independence-tagged "
            "context blocks ready for an LLM."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "chunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "chunk_id": {"type": "string"},
                            "text": {"type": "string"},
                            "source_id": {"type": "string"},
                            "score": {"type": "number"},
                        },
                        "required": ["chunk_id", "text"],
                    },
                },
                "max_clusters": {"type": "integer", "default": 5},
                "jaccard_threshold": {"type": "number", "default": 0.60},
            },
            "required": ["query", "chunks"],
        },
    }
]


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fireweed-guard-mcp", "version": "0.1.0"},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name != "sieve_chunks":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        raw_chunks = args.get("chunks") or []
        chunks = [
            Chunk(
                chunk_id=str(c["chunk_id"]),
                text=str(c["text"]),
                source_id=str(c.get("source_id", "")),
                score=float(c.get("score", 0.0)),
            )
            for c in raw_chunks
        ]
        sieve = Sieve(
            verifiers=[LexicalConflictVerifier()],
            jaccard_threshold=float(args.get("jaccard_threshold", 0.60)),
            max_clusters=int(args.get("max_clusters", 5)),
        )
        result = sieve.check(str(args.get("query", "")), chunks)
        payload = result.to_dict()
        payload["formatted_context"] = result.format_for_llm()
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = _handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
