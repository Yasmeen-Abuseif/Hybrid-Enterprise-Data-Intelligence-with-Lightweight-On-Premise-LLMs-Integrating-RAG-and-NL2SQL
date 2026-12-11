"""
Embedding service: wraps the local embedding model (via LM Studio) so the rest
of the RAG code does not care whether we are in MOCK or real mode.
"""
from __future__ import annotations

from typing import List

from backend.llm_client import llm


class EmbeddingService:
    """Produce dense vectors for chunks and queries."""

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return llm.embed(texts)

    def embed_query(self, query: str) -> List[float]:
        return llm.embed([query])[0]


embedding_service = EmbeddingService()
