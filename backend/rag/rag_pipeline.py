"""
End-to-end Retrieval-Augmented Generation pipeline.

Stages (mirroring Fig. 2 of the paper):
    query -> embed -> ANN search -> cross-encoder rerank
          -> dedup + normalise -> prompt assembly -> grounded generation

The pipeline returns not just the answer but also the retrieved context and the
ids of the chunks used, so the evaluation harness can compute retrieval metrics
(Recall@k, MRR, nDCG) and a faithfulness score (R1.8).
"""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

from config import settings
from backend.llm_client import llm
from backend.rag.embeddings import embedding_service
from backend.rag.ingest import ingest_document
from backend.rag.vector_store import get_vector_store
from backend.rag.rerank import rerank

_SYSTEM = (
    "You are an enterprise assistant. Answer ONLY from the provided context. "
    "If the context does not contain the answer, say you could not find it. "
    "Be concise and factual."
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _dedup(candidates: List[Dict]) -> List[Dict]:
    """Drop near-duplicate chunks (same normalised text)."""
    seen, out = set(), []
    for c in candidates:
        key = _normalise(c["text"]).lower()[:200]
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


class RAGPipeline:
    def __init__(self, workspace: str):
        self.workspace = workspace
        self.store = get_vector_store(workspace)

    # --------------------------------------------------------------- index ---
    def index_document(self, path: str) -> int:
        """Ingest, chunk, embed, and store one document. Returns #chunks."""
        records = ingest_document(path, self.workspace)
        if not records:
            return 0
        vectors = embedding_service.embed_texts([r["text"] for r in records])
        self.store.add(records, vectors)
        return len(records)

    def index_records(self, records: List[Dict]) -> int:
        """Index already-chunked records (used by the evaluation harness)."""
        if not records:
            return 0
        vectors = embedding_service.embed_texts([r["text"] for r in records])
        self.store.add(records, vectors)
        return len(records)

    # -------------------------------------------------------------- answer ---
    def answer(self, query: str, top_k: Optional[int] = None,
               top_n: Optional[int] = None, use_reranker: bool = True) -> Dict:
        """Answer a document question and return answer + evidence + timing."""
        t0 = time.time()
        top_k = top_k or settings.retrieval_top_k

        q_vec = embedding_service.embed_query(query)
        candidates = self.store.search(q_vec, top_k=top_k)
        candidates = _dedup(candidates)
        reranked = rerank(query, candidates, top_n=top_n, use_reranker=use_reranker)

        context_block = "\n\n".join(
            f"[{i+1}] ({c['doc_name']}#{c['position']}) {_normalise(c['text'])}"
            for i, c in enumerate(reranked)
        )
        prompt = f"Question: {query}\n\nContext:\n{context_block}\n\nAnswer:"
        answer = llm.chat(prompt, system=_SYSTEM) if reranked else \
            "No relevant information found."

        return {
            "agent": "rag",
            "answer": answer,
            "contexts": reranked,
            "retrieved_ids": [c["id"] for c in candidates],
            "used_ids": [c["id"] for c in reranked],
            "latency_ms": (time.time() - t0) * 1000.0,
        }
