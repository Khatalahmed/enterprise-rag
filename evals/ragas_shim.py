"""
============================================================
FILE: evals/ragas_shim.py
============================================================
WHAT:
    A compatibility shim. MUST be imported BEFORE `import ragas`.

WHY:
    ragas 0.4.3 does, at import time:
        from langchain_community.chat_models.vertexai import ChatVertexAI
    But that module path no longer exists in current langchain
    (Vertex moved to langchain-google-vertexai). So a bare
    `import ragas` crashes with ModuleNotFoundError — before
    ragas is even usable. We never use Vertex (our judge is
    Groq/Gemini), so we inject a dummy module to satisfy the
    import and let ragas load.

MECHANISM:
    - Register a fake module in sys.modules under the exact
      path ragas expects, exposing a dummy ChatVertexAI class.
    - Because it's in sys.modules already, Python's import of
      that path returns our stand-in instead of failing.
============================================================
"""

import sys
import types

_MODULE_PATH = "langchain_community.chat_models.vertexai"

if _MODULE_PATH not in sys.modules:
    _shim = types.ModuleType(_MODULE_PATH)

    class ChatVertexAI:  # dummy — ragas imports it but we never use Vertex
        pass

    _shim.ChatVertexAI = ChatVertexAI
    sys.modules[_MODULE_PATH] = _shim