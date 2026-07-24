<div align="center">

# 🧠 Enterprise Agentic RAG — Kubernetes Assistant

**A production-grade RAG system that stays accurate in a high-noise corpus — and actually ships.**

*Agentic retrieval · guardrails · LLM gateway · RAGAS evals · multimodal OCR — live on GCP Cloud Run with keyless CI/CD.*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![Qdrant](https://img.shields.io/badge/Vectors-Qdrant-DC244C)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Cloud Run](https://img.shields.io/badge/Deployed-GCP_Cloud_Run-4285F4?logo=googlecloud&logoColor=white)
![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub_Actions_(keyless_WIF)-2088FF?logo=githubactions&logoColor=white)
![Evals](https://img.shields.io/badge/Evals-RAGAS-2E7D32)

**🔗 Live demo:** `https://rag-krish-88751882426.asia-south1.run.app`
<sub>(scales to zero — the first request may cold-start ~30s)</sub>

</div>

---

## 🎯 The one idea

> A demo RAG that works on clean data is easy. A **production** RAG must survive a **noisy corpus**
> (~40% irrelevant docs), **stay on-topic** under adversarial prompts, **not go down** when a provider
> rate-limits, and **prove** its own quality. This project builds each of those defenses as a
> distinct layer — then containerizes it and ships it to the cloud with push-to-deploy CI/CD.

---

## 🏗️ Architecture

```
                              GCP Cloud Run (scale-to-zero, HTTPS)
                                          |
   User --> FastAPI /query --> [ GUARDRAILS ]  NeMo Colang + identity lock   (Gate 1)
                                          |   off-topic / jailbreak -> blocked before spending tokens
                                          v
                              [ PLANNER ]  intent: conversational vs technical
                                    |                    |
                          conversational            technical
                                    |                    v
                                    |          [ RETRIEVER ]  Qdrant search (15)
                                    |                        -> FlashRank rerank (5)
                                    |                        -> [Source: file] citations
                                    v                    v
                              [ RESPONDER ]  answer grounded in retrieved chunks
                                          |
                              [ LLM GATEWAY ]  Portkey — fallback · cache · retry
                                          |
                              all traced by Pydantic Logfire
```

---

## 🧩 What's inside (built layer by layer)

| Layer | Tech | The point |
|---|---|---|
| 🧭 **Agentic orchestration** | LangGraph (planner → retriever → responder) + memory | routes conversational vs technical — no tokens wasted retrieving for "hi" |
| 🔎 **Two-stage retrieval** | Qdrant (bi-encoder, 15) → **FlashRank** rerank (5) | precision on top of recall — survives the ~40% noise |
| 📄 **Source citations** | payload-tracked `[Source: filename]` | every answer cites the file it came from |
| 🛡️ **Guardrails** | NeMo Colang (Gate 1) + system-prompt identity lock (Gate 2) | blocks off-topic / jailbreaks *before* the LLM runs |
| 🔀 **LLM gateway** | Portkey (fallback · cache · retry on 429/503) | one provider rate-limiting doesn't take the system down |
| 🖼️ **Multimodal OCR** | PyMuPDF + **RapidOCR** (local, ONNX, CPU) | text locked inside slide/scan images becomes searchable |
| 📊 **Evaluation** | **RAGAS** (faithfulness / context recall / precision) + LLM-judge | measures quality instead of hoping |
| 🔭 **Observability** | Pydantic Logfire spans / traces / waterfall | see exactly which path each request took |
| 🔐 **Auth** | bearer-token gate on `/query` | the backend isn't open to the world |

---

## 🚀 Production story (the part most RAG demos skip)

- **Containerized** with a slim image — `python:3.11-slim` + **uv** installer, runtime-only deps
  (dropped torch/CUDA ~5 GB → **build time 12 min → 83 s**)
- **Deployed to GCP Cloud Run** — serverless, **scales to zero** (₹0 idle), secrets in Secret Manager
- **Keyless CI/CD** — GitHub Actions builds, pushes to Artifact Registry, and deploys on every push
  to `main`, authenticating via **Workload Identity Federation** — *no service-account key stored anywhere*
- **Self-maintaining** — a Cloud Scheduler job pings the vector DB every 2 days so the free-tier
  cluster never goes dormant before a demo

> **git push = deploy.** The manual-deploy phase lasted about three hours before CI/CD took over.

---

## 🧪 Battle-tested (real failures fixed along the way)

- **Dormant free-tier Qdrant** returned a bare `404` while the console showed "Healthy" → root-caused
  to idle-suspension; added the keep-alive pinger
- **Multimodal provider walls:** Gemini Vision (free-trial billing ≠ paid tier) and Groq (no vision
  model) → pivoted to **local RapidOCR** — zero keys, zero cost, serving container untouched
- **Google disabled unrestricted API keys** (2026-06-19) → fixed via key API-target restrictions

---

## ▶️ Run it

**Local (Docker — closest to production):**
```bash
docker build -t rag-krish .
docker run --rm -p 8501:8501 --env-file .env rag-krish
#  UI -> http://localhost:8501    ·    API docs -> http://localhost:8000/docs
```

**Local (dev):**
```bash
uv pip install -r requirements.txt
uvicorn app.main:app --reload            # backend
streamlit run ui/app.py                  # chat UI
```

**Ingest documents (with multimodal OCR):**
```bash
python -m app.injection.processor data --wipe
```

**Evaluate:**
```bash
python -m evals.run_eval                 # RAGAS + LLM-judge over the golden set
```

---

## 📁 Project layout

```
app/
├── injection/            # ingestion: loaders/ · chunking/ · processor.py · vision.py · ocr_pipeline.py
├── services/retrieval/   # embeddings · qdrant search · FlashRank reranker
├── agents/               # state · nodes (planner/retriever/responder) · graph
├── guardrails/           # NeMo colang rules + engine
├── gateway/              # Portkey client
└── main.py               # FastAPI backend (+ bearer auth)
ui/app.py                 # Streamlit chat UI (citations, security demo, live stats)
evals/                    # golden dataset + RAGAS + LLM-judge harness
.github/workflows/        # keyless CI/CD -> Cloud Run
Dockerfile                # slim image (uv, runtime-only deps)
```

---

## 🧰 Stack

`LangGraph` · `Qdrant` · `FlashRank` · `Gemini embeddings` · `Groq (Llama-3.3-70B)` · `Portkey` ·
`NeMo Guardrails` · `RAGAS` · `RapidOCR` · `FastAPI` · `Streamlit` · `Pydantic Logfire` ·
`Docker` + `uv` · `GCP Cloud Run` · `Artifact Registry` · `Secret Manager` · `GitHub Actions (WIF)`

<div align="center">

---

*Built by hand, layer by layer — from ingestion to a deployed, auto-deploying, evaluated, multimodal RAG.*

</div>
