"""
Streamlit frontend for the Hybrid Enterprise Intelligence system.

A single chat-style interface that hides the routing from the user: they upload
documents and datasets, then ask questions; the backend decides whether each
question goes to RAG or NL2SQL.

Run with:
    streamlit run frontend/app.py
Set BACKEND_URL if the API is not on http://localhost:8000.
"""
from __future__ import annotations

import os
import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Enterprise Intelligence", page_icon="🔎", layout="wide")
st.title("🔎 Hybrid Enterprise Intelligence")
st.caption("Ask questions across your documents (RAG) and your data (NL2SQL). "
           "Routing is automatic, deterministic, and shown for every answer.")


def api(method: str, path: str, **kw):
    url = f"{BACKEND}{path}"
    resp = requests.request(method, url, timeout=180, **kw)
    resp.raise_for_status()
    return resp.json()


# ----------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.header("Workspace")
    try:
        workspaces = api("GET", "/workspaces")["workspaces"]
    except Exception as exc:
        st.error(f"Backend not reachable at {BACKEND}: {exc}")
        st.stop()

    ws = st.selectbox("Select workspace", options=workspaces or ["(none yet)"])
    new_ws = st.text_input("…or create a new one")
    if st.button("Create workspace") and new_ws:
        api("POST", "/workspaces", json={"name": new_ws})
        st.rerun()

    if ws and ws != "(none yet)":
        st.subheader("Upload documents (PDF/TXT)")
        doc = st.file_uploader("Document", type=["pdf", "txt", "md"], key="doc")
        if doc and st.button("Upload + index document"):
            api("POST", f"/workspaces/{ws}/upload",
                files={"file": (doc.name, doc.getvalue())})
            n = api("POST", f"/workspaces/{ws}/index")["indexed_chunks"]
            st.success(f"Indexed {n} chunks.")

        st.subheader("Upload data (CSV/XLSX)")
        tab = st.file_uploader("Dataset", type=["csv", "xlsx"], key="tab")
        if tab and st.button("Upload dataset"):
            summary = api("POST", f"/workspaces/{ws}/tabular/upload",
                          files={"file": (tab.name, tab.getvalue())})
            st.success(f"Loaded table '{summary['table']}' "
                       f"({summary['rows']} rows).")


# -------------------------------------------------------------- chat area ---
if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

prompt = st.chat_input("Ask a question about your documents or data…")
if prompt and ws and ws != "(none yet)":
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing and answering…"):
            res = api("POST", f"/workspaces/{ws}/ask", json={"query": prompt})
        answer = res.get("answer") or "(no answer)"
        st.markdown(answer)
        routed = res["routed_to"].upper()
        badge = f"routed to **{routed}**"
        if res["used_fallback"]:
            badge += f" → fell back to **{res['final_agent'].upper()}**"
        conf = res["routing"]["confidence"]
        st.caption(f"{badge} · confidence {conf} · "
                   f"{res.get('latency_ms', 0):.0f} ms"
                   + (f" · SQL: `{res['sql']}`" if res.get("sql") else ""))
    st.session_state.history.append({"role": "assistant", "content": answer})
