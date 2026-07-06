"""
============================================================
FILE: app/gateway/client.py
============================================================
WHAT:  Portkey LLM gateway client. get_langchain_llm() returns
       a Portkey-backed ChatOpenAI (drop-in for ChatGroq).
WHY:   Direct Groq = one outage kills the app. Gateway adds
       fallback, cache, retry, cost/latency observability.
FLOW:  node -> get_langchain_llm() -> ChatOpenAI@Portkey ->
       Portkey applies SAVED config (pc-...): cache check ->
       @rag/70b -> retry 429/503 -> fallback @brag/8b.
MECHANISM (2 gotchas fixed):
   1. ChatOpenAI not ChatGroq — Portkey is an OpenAI-compatible
      proxy; ChatGroq can't be pointed at a proxy.
   2. Config passed as SAVED slug via a MANUAL header (raw
      string). createHeaders JSON-encodes it -> Portkey rejects
      as inline when block_inline_config is on.
============================================================
"""

import json
import logfire
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI

from app.config import settings


# Documentation of the policy SAVED in Portkey as PORTKEY_CONFIG (pc-...).
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {"attempts": 2, "on_status_codes": [429, 503]},
    "targets": [
        {"override_params": {"model": f"@{settings.GROQ_SLUG}/llama-3.3-70b-versatile"}},
        {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/llama-3.1-8b-instant"}},
    ],
}

# Native Portkey client — references the SAVED config by id
portkey_client = Portkey(
    api_key=settings.PORTKEY_API_KEY,
    config=settings.PORTKEY_CONFIG,
)


def get_langchain_llm(feature: str = "rag") -> ChatOpenAI:
    """Portkey-backed ChatOpenAI. Config sent as a RAW slug via manual header."""
    return ChatOpenAI(
        api_key=settings.PORTKEY_API_KEY,
        base_url=PORTKEY_GATEWAY_URL,
        model=f"@{settings.GROQ_SLUG}/llama-3.3-70b-versatile",
        temperature=0,
        default_headers={
            "x-portkey-api-key": settings.PORTKEY_API_KEY,
            "x-portkey-config": settings.PORTKEY_CONFIG,   # raw slug, not JSON
            "x-portkey-metadata": json.dumps({
                "feature": feature,
                "_user": "rag-system",
                "environment": "development",
            }),
        },
    )


def extract_cache_status(response) -> str:
    """Read x-portkey-cache-status from a native Portkey response ('HIT'/'MISS')."""
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"