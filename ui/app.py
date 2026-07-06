"""
============================================================
FILE: ui/app.py
============================================================
WHAT:
    The Streamlit chat front end. A web page where a human
    types a question, it POSTs to our FastAPI /query route,
    and the answer streams back — with a live metrics bar
    (route / chunks / latency), the agent's reasoning steps,
    and ranked retrieved sources.

WHY:
    The backend is invisible — Swagger is for developers.
    A chat UI makes the whole system real. It owns NO
    intelligence: every decision (route, retrieve, answer,
    remember) happens server-side. The UI just sends text
    and RENDERS the JSON the backend already returns. The
    "dashboard feel" comes from surfacing thought_process
    and sources well — not from extra backend work.

FLOW:
    user types in st.chat_input
      -> append to on-screen history
      -> POST {q, thread_id=session_id} to /query (timed)
      -> backend runs the whole graph, returns JSON
      -> render metrics bar (route, #chunks, latency)
      -> render thought_process steps (the route it took)
      -> stream the answer character-by-character
      -> render ranked sources (collapsible)
      -> store answer so history survives Streamlit reruns

LOGIC:
    - session_id (uuid) == the memory thread_id. One
      browser session = one conversation thread server-side.
      "Clear" mints a NEW uuid = fresh memory.
    - st.session_state.messages: Streamlit RERUNS this whole
      script on every interaction, so chat history must live
      in session_state or it vanishes.
    - route is derived from thought_process text: if it
      contains "Technical" the graph went through retrieval.

MECHANISM:
    - requests.post(url, json=payload): plain HTTP to the
      API — front end and back end are separate processes
      on different ports, talking JSON.
    - st.columns + st.metric: the at-a-glance metrics bar.
    - st.chat_message / st.chat_input: Streamlit chat widgets.
    - the char-by-char loop with time.sleep is a cosmetic
      "typing" stream.
    - logfire is best-effort here; if this 2nd process can't
      reach it, the UI still works.
============================================================
"""

import os
import time
import uuid
import requests
import streamlit as st
from dotenv import load_dotenv

# Load .env from the project root (one level up from ui/)
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(dotenv_path=env_path)

# Best-effort observability (CLI-auth based; degrade gracefully)
try:
    import logfire
    logfire.configure(service_name="enterprise-rag-ui")
    LOGFIRE_STATUS = "Connected & Tracing"
except Exception as e:
    LOGFIRE_STATUS = f"Standby ({e})"

# --- PAGE CONFIG ---
st.set_page_config(page_title="Enterprise Agentic RAG", page_icon="🤖", layout="wide")

AI_AVATAR = "🤖"
USER_AVATAR = "👤"

# --- SESSION MANAGEMENT ---
# session_id doubles as the backend memory thread_id
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.title("🧠 Agent OS")
    st.markdown("---")
    st.success(f"Logfire: {LOGFIRE_STATUS}")
    st.info(f"Memory ID: {st.session_state.session_id[:8]}")
    st.caption("Same Memory ID = same conversation thread on the server.")
    if st.button("🗑️ Clear History & Memory", use_container_width=True, type="primary"):
        # New uuid => new memory thread on the server = fresh start
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# --- MAIN CHAT ---
st.title("🤖 Enterprise Agentic Assistant")
st.caption("Ask about Kubernetes docs. Watch the route, retrieval, and latency live.")

# Replay stored history (Streamlit reruns the script every interaction)
for message in st.session_state.messages:
    avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask about your documentation..."):
    # Show + store the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)

    # Assistant turn
    with st.chat_message("assistant", avatar=AI_AVATAR):
        data = {}
        elapsed = 0.0
        with st.status("🔍 Agent is thinking...", expanded=True) as status:
            try:
                base_url = os.getenv("BACKEND_URL", "http://localhost:8000")
                payload = {"q": prompt, "thread_id": st.session_state.session_id}

                start = time.time()                      # measure latency
                response = requests.post(f"{base_url}/query", json=payload, timeout=60)
                elapsed = time.time() - start
                data = response.json()

                # Show the reasoning steps (which route the graph took)
                for step in data.get("thought_process", []):
                    st.write(f"⚙️ {step}")

                status.update(label="✅ Answer Synthesized", state="complete", expanded=False)
            except Exception as e:
                status.update(label="❌ Connection Failed", state="error")
                st.error(f"Backend Offline: {e}")
                st.stop()

        # --- LIVE METRICS BAR: route, chunk count, latency ---
        sources = data.get("sources", [])
        plan_text = " ".join(data.get("thought_process", []))
        route = "🔬 Technical (RAG)" if "Technical" in plan_text else "💬 Conversational"
        c1, c2, c3 = st.columns(3)
        c1.metric("Route", route)
        c2.metric("Chunks Retrieved", len(sources))
        c3.metric("Response Time", f"{elapsed:.2f}s")

        # --- STREAM THE ANSWER (cosmetic typing effect) ---
        answer_placeholder = st.empty()
        full_answer = data.get("answer", "No response.")
        curr_text = ""
        for char in full_answer:
            curr_text += char
            answer_placeholder.markdown(curr_text + "▌")
            time.sleep(0.003)
        answer_placeholder.markdown(full_answer)

        # --- RANKED SOURCE CARDS ---
        if sources:
            with st.expander(f"📄 Retrieved Context — {len(sources)} chunks (ranked)"):
                for i, source in enumerate(sources):
                    st.markdown(f"**#{i+1} most relevant**")
                    st.info(source[:800] + ("…" if len(source) > 800 else ""))
        else:
            st.caption("ℹ️ No retrieval — answered from memory (tokens saved).")

        # Persist the answer so it survives the next rerun
        st.session_state.messages.append({"role": "assistant", "content": full_answer})