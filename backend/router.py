"""
Deterministic, schema-aware query router.

This is the component Reviewer 1 (R1.2) asked to be formally specified.  The code
below is a line-for-line implementation of Algorithm 1 in the paper, so a reader
can check one against the other.

Decision function
-----------------
For a query q with:
    kw(q)      = normalised strength of analytical/aggregation keywords,
    schema(q)  = normalised overlap between q and the workspace schema vocabulary,
    doc(q)     = normalised strength of document/explanation cues,
we compute
    score_sql(q) = ALPHA*kw(q) + BETA*schema(q) - GAMMA*doc(q)
and route to the NL2SQL agent iff score_sql(q) >= TAU, otherwise to RAG.
A query is 'ambiguous' when |score_sql(q) - TAU| < DELTA; ambiguity enables a
one-shot fallback to the other pathway (handled by the pipelines).

All weights (ALPHA, BETA, GAMMA, TAU, DELTA) and the keyword lists live in
config.py so the paper can quote exact values and experiments can override them.

Complexity (R1.1): with |q| = m query tokens and a hashed keyword/schema set,
matching is O(m) time and O(|V|) space -- independent of corpus/DB size.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set

from config import settings

# Saturation constant: how many matched cues count as a "full" signal (=1.0).
_SATURATION = 2.0


@dataclass
class RouteDecision:
    """The result of routing a single query."""
    agent: str                       # "nl2sql" or "rag"
    score_sql: float                 # value of the decision function
    confidence: float                # |score_sql - TAU|
    ambiguous: bool                  # confidence < DELTA
    signals: dict                    # {"kw":.., "schema":.., "doc":..}
    matched: dict = field(default_factory=dict)  # which terms fired (for auditing)

    def alternative(self) -> str:
        """The pathway NOT chosen -- used by the fallback mechanism."""
        return "rag" if self.agent == "nl2sql" else "nl2sql"


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _count_phrase_hits(text_lower: str, phrases: Iterable[str]) -> List[str]:
    """Return the phrases (multi-word allowed) that occur in the text."""
    hits = []
    for p in phrases:
        if p in text_lower:
            hits.append(p)
    return hits


def _normalise(n_hits: int) -> float:
    """Map a raw hit count to a bounded [0, 1] signal."""
    return min(1.0, n_hits / _SATURATION)


def route(query: str, schema_vocab: Optional[Set[str]] = None) -> RouteDecision:
    """Route a query to the NL2SQL or RAG agent (Algorithm 1).

    Parameters
    ----------
    query : str
        The user's natural-language question.
    schema_vocab : set of str, optional
        Lower-cased table names, column names, and their synonyms for the active
        workspace.  When omitted, the schema signal is 0 (pure lexical routing).
    """
    q_lower = query.lower()
    tokens = set(_tokenize(query))

    # 1) analytical / aggregation keyword signal
    kw_hits = _count_phrase_hits(q_lower, settings.sql_keywords)
    kw = _normalise(len(kw_hits))

    # 2) schema-term overlap signal
    schema_hits: List[str] = []
    if schema_vocab:
        schema_hits = sorted(tokens & {s.lower() for s in schema_vocab})
    schema = _normalise(len(schema_hits))

    # 3) document / explanation cue signal
    doc_hits = _count_phrase_hits(q_lower, settings.doc_keywords)
    doc = _normalise(len(doc_hits))

    # 4) decision function
    score_sql = (settings.router_alpha * kw
                 + settings.router_beta * schema
                 - settings.router_gamma * doc)

    agent = "nl2sql" if score_sql >= settings.router_tau else "rag"
    confidence = abs(score_sql - settings.router_tau)
    ambiguous = confidence < settings.router_delta

    return RouteDecision(
        agent=agent,
        score_sql=round(score_sql, 4),
        confidence=round(confidence, 4),
        ambiguous=ambiguous,
        signals={"kw": kw, "schema": schema, "doc": doc},
        matched={"kw": kw_hits, "schema": schema_hits, "doc": doc_hits},
    )


def batch_route(queries: List[str], schema_vocab: Optional[Set[str]] = None) -> List[RouteDecision]:
    """Convenience helper for evaluation runs."""
    return [route(q, schema_vocab) for q in queries]
