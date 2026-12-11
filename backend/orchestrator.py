"""
Hybrid orchestrator: the glue that unifies routing + the two agents.

Flow for an auto-routed question (the /ask endpoint):
  1. Build the schema vocabulary for the workspace (for the router's schema signal).
  2. Route the query with the deterministic router (backend/router.py).
  3. Run the chosen pipeline (RAG or NL2SQL).
  4. FALLBACK RECOVERY: if the query was ambiguous OR the primary result is
     unsatisfactory (RAG found nothing / SQL failed or returned nothing), run the
     other pipeline once and keep whichever result is satisfactory.

The fallback can be disabled (``enable_fallback=False``) to reproduce the
"no fallback recovery" ablation (R1.15 / Ablation B in the paper).
"""
from __future__ import annotations

from typing import Dict, Optional

from backend.router import route, RouteDecision
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.nl2sql_pipeline import NL2SQLPipeline
from backend.nl2sql.schema_catalog import schema_vocab

_NO_INFO = "no relevant information found"


class HybridOrchestrator:
    def __init__(self, workspace: str):
        self.workspace = workspace
        self.rag = RAGPipeline(workspace)
        self.nl2sql = NL2SQLPipeline(workspace)

    def _vocab(self):
        return schema_vocab(self.nl2sql.catalog)

    @staticmethod
    def _unsatisfactory(result: Dict) -> bool:
        """True when a pipeline result should trigger fallback."""
        if result["agent"] == "nl2sql":
            return (not result.get("success")) or (not result.get("rows"))
        # RAG
        ans = (result.get("answer") or "").strip().lower()
        return (not result.get("used_ids")) or (_NO_INFO in ans) or (ans == "")

    def _run(self, agent: str, query: str, **kw) -> Dict:
        if agent == "nl2sql":
            return self.nl2sql.answer(query, **kw)
        return self.rag.answer(query, **kw)

    def ask(self, query: str, enable_fallback: bool = True,
            enable_schema_terms: bool = True) -> Dict:
        """Route and answer, with optional fallback recovery.

        ``enable_schema_terms=False`` reproduces Ablation A (no schema-term
        matching): the router runs on lexical cues only.
        """
        vocab = self._vocab() if enable_schema_terms else None
        decision: RouteDecision = route(query, vocab)

        primary = self._run(decision.agent, query)
        used_fallback = False

        if enable_fallback and (decision.ambiguous or self._unsatisfactory(primary)):
            secondary = self._run(decision.alternative(), query)
            if not self._unsatisfactory(secondary):
                primary = secondary
                used_fallback = True

        return {
            "workspace": self.workspace,
            "query": query,
            "routed_to": decision.agent,
            "final_agent": primary["agent"],
            "used_fallback": used_fallback,
            "routing": {
                "score_sql": decision.score_sql,
                "confidence": decision.confidence,
                "ambiguous": decision.ambiguous,
                "signals": decision.signals,
                "matched": decision.matched,
            },
            "answer": primary.get("answer"),
            "sql": primary.get("sql"),
            "latency_ms": primary.get("latency_ms"),
            "detail": primary,
        }
