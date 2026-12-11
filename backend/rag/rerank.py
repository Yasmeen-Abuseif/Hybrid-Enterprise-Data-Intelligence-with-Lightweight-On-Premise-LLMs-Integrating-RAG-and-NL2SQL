"""
Cross-encoder reranking.

After ANN search returns a candidate list, a cross-encoder re-scores each
(query, chunk) pair jointly, which is more precise than the bi-encoder used for
retrieval.  If sentence-transformers is unavailable (or in MOCK mode), we fall
back to keeping the retrieval order -- so the pipeline still works, just without
the extra precision.  The rerank on/off switch is one of the ablations (R1.15).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from config import settings

_reranker = None
_load_failed = False


def _get_reranker():
    global _reranker, _load_failed
    if _reranker is not None or _load_failed:
        return _reranker
    if settings.mock_llm:
        _load_failed = True
        return None
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
        _reranker = CrossEncoder(settings.reranker_model)
    except Exception:
        _load_failed = True
        _reranker = None
    return _reranker


def rerank(query: str, candidates: List[Dict], top_n: Optional[int] = None,
           threshold: Optional[float] = None, use_reranker: bool = True) -> List[Dict]:
    """Return the top-n candidates after cross-encoder reranking.

    Parameters
    ----------
    use_reranker : bool
        Set False to ablate reranking (keeps retrieval order).  Reviewer R1.15.
    """
    top_n = top_n or settings.rerank_top_n
    threshold = settings.rerank_threshold if threshold is None else threshold

    model = _get_reranker() if use_reranker else None
    if model is None:
        # Fallback: keep the retrieval order, trim to top_n.
        return candidates[:top_n]

    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    ranked = [c for c in ranked if c["rerank_score"] >= threshold]
    return ranked[:top_n]
