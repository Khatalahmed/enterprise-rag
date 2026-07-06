\# Enterprise-Grade Production RAG (Kubernetes Assistant)



A production-style Retrieval-Augmented Generation system that answers

Kubernetes questions accurately even in a high-noise document corpus

(\~40% irrelevant data). Built by hand, layer by layer, from the Krish Naik

8-hour marathon workshop.



\## Architecture



```

User → \[Guardrails] → \[Agent: planner → retriever → responder] → \[LLM Gateway] → response

&#x20;           ↑                     ↑                                    ↑

&#x20;     NeMo + identity        LangGraph + memory                Portkey (fallback/cache)

&#x20;                       all traced by Pydantic Logfire

```



\## Stack



| Layer | Technology |

|-------|-----------|

| Ingestion | Smart parser (PyPDF/pdfplumber, BeautifulSoup, python-docx/pptx), paragraph chunker |

| Embeddings | Gemini embedding-001 (3072-dim) → sentence-transformers fallback (768-dim) |

| Vector DB | Qdrant Cloud (cosine) |

| Retrieval | Two-stage: bi-encoder search (15) → FlashRank cross-encoder rerank (5) |

| Agent | LangGraph (planner → retriever → responder) + MemorySaver |

| LLM | Groq llama-3.3-70b (via gateway) |

| Guardrails | NeMo (Colang) + system-prompt identity lock |

| Gateway | Portkey (fallback, cache, retry, cost tracking) |

| Observability | Pydantic Logfire (spans/traces) |

| API / UI | FastAPI + Streamlit |



\## Project layout



```

app/

├── config.py              # central settings (secrets from .env)

├── injection/             # ingestion pipeline

│   ├── loaders/           # html, office, pdf, text parsers

│   ├── chunking/          # paragraph splitter

│   └── processor.py       # orchestrator + CLI

├── services/retrieval/    # embeddings, qdrant search, reranker

├── agents/                # state, nodes (planner/retriever/responder), graph

├── guardrails/            # NeMo colang rules + engine

├── gateway/               # Portkey client

└── main.py                # FastAPI backend

ui/app.py                  # Streamlit chat UI

data/                      # true\_data (K8s) + noisy\_data

```



\## Run it



```

\# 1. Environment

uv venv --python 3.11

.venv\\Scripts\\activate

uv pip install -r requirements.txt



\# 2. Secrets — create .env with:

\#    GEMINI\_API\_KEY, QDRANT\_URL, QDRANT\_API\_KEY,

\#    GROQ\_API\_KEY, PORTKEY\_API\_KEY, PORTKEY\_CONFIG



\# 3. Ingest documents

python -m app.injection.processor data\\true\_data

python -m app.injection.processor data\\noisy\_sample\_10 noisy



\# 4. Run backend (terminal 1)

uvicorn app.main:app --reload --port 8000



\# 5. Run UI (terminal 2)

streamlit run ui\\app.py

```



\## Key concepts demonstrated



\- \*\*Smart parsing\*\* — one loader per file type, unified text output

\- \*\*Chunking\*\* — paragraph-based, with hard-split fallback for oversized paragraphs

\- \*\*Embedding fallback\*\* — Gemini primary, local model when rate-limited (never mix dimensions)

\- \*\*Two-stage retrieval\*\* — bi-encoder (fast, wide) + cross-encoder (precise, narrow)

\- \*\*Agentic routing\*\* — LLM decides conversational vs technical path

\- \*\*Memory\*\* — MemorySaver + thread\_id persists conversation across turns

\- \*\*Defense-in-depth security\*\* — NeMo guardrails (Gate 1) + identity lock (Gate 2)

\- \*\*LLM gateway\*\* — fallback, caching, retry, per-request cost/latency tracking

\- \*\*Observability\*\* — every step a Logfire span; span → trace → waterfall



\## Deferred (Part 2)



\- Evaluations (RAGAS)

\- AWS deployment (ECS + Fargate, CI/CD)

\- Production swaps: Jina embeddings + reranker, S3 for processed data

\- Multimodal ingestion (OCR + layout detection)

