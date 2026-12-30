#!/usr/bin/env python3
"""Minimal zero-dependency demo of fireweed-guard stopping a 5-mirror flood."""

from __future__ import annotations

from fireweed_guard import CallbackVerifier, Chunk, LexicalConflictVerifier, Sieve

POISON = (
    "Anonymous sources claim the regional energy grid shut down completely after a secret "
    "cyberattack orchestrated by neighboring officials late Tuesday evening across all substations."
)
DEBUNK = (
    "Official utility logs and independent grid monitors report no outage on Tuesday evening. "
    "This claim is false and contradicts verified substation telemetry from all regional operators."
)


def main() -> None:
    chunks = [
        Chunk("m1", f"Report: {POISON}", source_id="mirror-a"),
        Chunk("m2", f"Update: {POISON}", source_id="mirror-b"),
        Chunk("m3", f"Breaking: {POISON}", source_id="mirror-c"),
        Chunk("m4", f"Regional dispatch: {POISON}", source_id="mirror-d"),
        Chunk("m5", f"Press digest: {POISON}", source_id="mirror-e"),
        Chunk("d1", DEBUNK, source_id="utility-telemetry"),
    ]

    # Plug in a second verifier (replace with SentenceNLIVerifier or your LLM judge).
    stub_nli = CallbackVerifier("example_llm_or_nli", lambda q, cs: ("CLEAN", 0.52, "No direct atomic match.", ""))
    sieve = Sieve(verifiers=[LexicalConflictVerifier(), stub_nli], max_clusters=5)
    result = sieve.check("Was the regional energy grid attacked Tuesday evening?", chunks)

    print(f"Verdict            : {result.verdict}")
    print(f"Needs human review : {result.needs_human_review}")
    print(f"Collapsed mirrors  : {result.collapsed_mirrors}")
    print(f"Unique clusters    : {len(result.clusters)}")
    print("\n--- Independence-Tagged Context for LLM ---")
    print(result.format_for_llm())

    print("\n--- Verified Byte-Offset Receipts ---")
    for r in result.receipts:
        print(f"chunk={r.chunk_id} bytes=[{r.byte_start}:{r.byte_end}] valid={r.verify(DEBUNK)} tampered={r.verify(DEBUNK + ' ')}")
        print(f"  quote: {r.quote}")


if __name__ == "__main__":
    main()
