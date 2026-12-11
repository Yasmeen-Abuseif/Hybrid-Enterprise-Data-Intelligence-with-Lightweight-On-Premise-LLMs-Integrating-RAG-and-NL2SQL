"""
FastAPI backend for the Hybrid Enterprise Intelligence system.

Endpoints mirror Table 1 of the paper.  Run with:
    uvicorn backend.main:app --reload --port 8000
(from the repository root, with the repo root on PYTHONPATH).
"""
from __future__ import annotations

import os
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from backend.models import (WorkspaceCreate, QueryRequest, RAGResponse,
                            NL2SQLResponse, HybridResponse)
from backend.workspace import workspace_manager
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.ingest_tabular import ingest_tabular
from backend.nl2sql.nl2sql_pipeline import NL2SQLPipeline
from backend.orchestrator import HybridOrchestrator
from backend.llm_client import llm

app = FastAPI(title="Hybrid Enterprise Intelligence API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "mock_llm": settings.mock_llm}


# --------------------------------------------------------------- workspaces ---
@app.get("/workspaces")
def list_workspaces():
    return {"workspaces": workspace_manager.list()}


@app.post("/workspaces")
def create_workspace(body: WorkspaceCreate):
    return workspace_manager.create(body.name)


# ---------------------------------------------------------------- documents ---
@app.post("/workspaces/{name}/upload")
async def upload_document(name: str, file: UploadFile = File(...)):
    content = await file.read()
    path = workspace_manager.save_upload(name, file.filename, content)
    return {"saved": os.path.basename(path)}


@app.post("/workspaces/{name}/index")
def index_workspace(name: str):
    """Index every document currently uploaded to the workspace."""
    if not workspace_manager.exists(name):
        raise HTTPException(404, "Workspace not found")
    pipeline = RAGPipeline(name)
    doc_dir = os.path.join(settings.workspaces_dir, name, "documents")
    total = 0
    for fname in workspace_manager.documents(name):
        total += pipeline.index_document(os.path.join(doc_dir, fname))
    return {"indexed_chunks": total}


@app.post("/workspaces/{name}/query", response_model=RAGResponse)
def rag_query(name: str, body: QueryRequest):
    result = RAGPipeline(name).answer(body.query)
    return RAGResponse(agent="rag", answer=result["answer"],
                       used_ids=result["used_ids"], latency_ms=result["latency_ms"])


# ----------------------------------------------------------- structured data ---
@app.post("/workspaces/{name}/tabular/upload")
async def upload_tabular(name: str, file: UploadFile = File(...)):
    if not workspace_manager.exists(name):
        workspace_manager.create(name)
    content = await file.read()
    tmp = workspace_manager.save_upload(name, file.filename, content)
    summary = ingest_tabular(tmp, name)
    return summary


@app.post("/workspaces/{name}/nl2sql/query", response_model=NL2SQLResponse)
def nl2sql_query(name: str, body: QueryRequest):
    result = NL2SQLPipeline(name).answer(body.query)
    return NL2SQLResponse(**{k: result[k] for k in
                             ["agent", "sql", "success", "answer", "latency_ms",
                              "columns", "rows"]})


# -------------------------------------------------------------- hybrid /ask ---
@app.post("/workspaces/{name}/ask", response_model=HybridResponse)
def ask(name: str, body: QueryRequest):
    if not workspace_manager.exists(name):
        raise HTTPException(404, "Workspace not found")
    result = HybridOrchestrator(name).ask(
        body.query, enable_fallback=body.enable_fallback,
        enable_schema_terms=body.enable_schema_terms)
    return HybridResponse(**{k: result[k] for k in
                             ["workspace", "query", "routed_to", "final_agent",
                              "used_fallback", "routing", "answer", "sql",
                              "latency_ms"]})


# -------------------------------------------------------------------- models ---
@app.get("/models")
def list_models():
    """List local models (from LM Studio, or a static list in MOCK mode)."""
    if settings.mock_llm:
        return {"models": ["gemma-3n-e4b", "qwen3-vl-8b",
                            "ministral-3-14b-reasoning", "phi-4"]}
    try:
        import requests
        resp = requests.get(f"{settings.llm_base_url}/models",
                            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                            timeout=settings.request_timeout_s)
        return resp.json()
    except Exception as exc:
        raise HTTPException(502, f"Could not reach model server: {exc}")
