"""fireweed-guard: drop-in anti-poisoning middleware for RAG and MCP pipelines."""

from .clustering import cluster_mirrors
from .models import Chunk, Cluster, SieveResult, SpanReceipt, VerifierVerdict, make_span_receipt
from .sieve import Sieve
from .verifiers import CallbackVerifier, LexicalConflictVerifier, SentenceNLIVerifier

__all__ = [
    "Chunk",
    "Cluster",
    "Sieve",
    "SieveResult",
    "SpanReceipt",
    "VerifierVerdict",
    "CallbackVerifier",
    "LexicalConflictVerifier",
    "SentenceNLIVerifier",
    "cluster_mirrors",
    "make_span_receipt",
]

__version__ = "0.1.0"
