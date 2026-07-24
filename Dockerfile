# ============================================================
# Dockerfile — packages the RAG app (backend + UI) into one image
# ============================================================
# WHAT:  One container running FastAPI (:8000) + Streamlit (:$PORT).
# WHY:   Portable, reproducible unit that runs identically on
#        Cloud Run. Only queries Qdrant (already cloud) — no
#        local data needed.
# NOTE:  Cloud Run injects PORT and routes traffic ONLY there —
#        so Streamlit binds ${PORT:-8501} (8501 when local).
#        FastAPI stays on 8000, internal to the container.
# ============================================================

FROM python:3.11-slim

# System libraries some Python deps compile against
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# uv — fast installer (10-20x pip); consumes requirements files as-is
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Install RUNTIME deps only (own layer -> cached unless the file changes)
# --system: no venv needed — the container IS the isolated env
COPY requirements.docker.txt .
RUN uv pip install --system --no-cache -r requirements.docker.txt

# Copy only the runtime code (data/ excluded via .dockerignore)
COPY app ./app
COPY ui ./ui

# Streamlit UI is the public port (Cloud Run overrides via $PORT)
EXPOSE 8501

# Run BOTH processes: backend in background, UI in foreground.
# Streamlit calls the backend on localhost:8000 (same container).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8000 & streamlit run ui/app.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true"]