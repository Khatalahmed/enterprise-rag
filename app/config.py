"""
============================================================
FILE: app/config.py
============================================================
WHAT:  Central config hub. Loads secrets from .env, defines
       static settings, exposes ONE shared object: settings.
WHY:   Config in ONE place. Secrets from .env (never in code
       or git); static values (models, slugs) here.
FLOW:  .env -> load_dotenv() -> os.getenv() -> Settings -> settings
MECHANISM: python-dotenv parses .env at startup; os.getenv reads
       env vars; one instance shared app-wide (singleton).
============================================================
"""

import os
from dotenv import load_dotenv

# Read .env and inject into environment. Without this, os.getenv -> None.
load_dotenv()


class Settings:
    # --- GEMINI EMBEDDINGS (chunks -> 3072-dim vectors) ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"  # static config, not a secret

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "llama-3.3-70b-versatile"
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # --- LLM GATEWAY (PORTKEY) ---
    # slugs point at the two Groq integrations created in Portkey:
    #   @rag  -> primary  (llama-3.3-70b-versatile)
    #   @brag -> fallback (llama-3.1-8b-instant)
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    GROQ_SLUG = "rag"
    GROQ_SLUG_2 = "brag"
    # newer Portkey blocks inline config -> reference SAVED config by id
    PORTKEY_CONFIG = os.getenv("PORTKEY_CONFIG")  # pc-...

    # --- API AUTH ---
    # Bearer token protecting /query and /graph. Unset -> routes are
    # OPEN (local dev convenience); set in production (Secret Manager).
    RAG_API_KEY = os.getenv("RAG_API_KEY")


# single shared instance — import this everywhere
settings = Settings()