"""Pydantic request/response models for the API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class WorkspaceCreate(BaseModel):
    name: str


class QueryRequest(BaseModel):
    query: str
    enable_fallback: bool = True
    enable_schema_terms: bool = True


class RAGResponse(BaseModel):
    agent: str
    answer: str
    used_ids: List[str] = []
    latency_ms: float


class NL2SQLResponse(BaseModel):
    agent: str
    sql: str
    success: bool
    answer: str
    latency_ms: float
    columns: List[str] = []
    rows: List[List[Any]] = []


class HybridResponse(BaseModel):
    workspace: str
    query: str
    routed_to: str
    final_agent: str
    used_fallback: bool
    routing: Dict[str, Any]
    answer: Optional[str] = None
    sql: Optional[str] = None
    latency_ms: Optional[float] = None
