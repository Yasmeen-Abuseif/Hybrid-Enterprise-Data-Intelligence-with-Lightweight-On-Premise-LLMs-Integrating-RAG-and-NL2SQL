"""
Answer-quality, retrieval, and SQL metrics.

Covers the metrics Reviewer 1 (R1.8/R1.9) asked for, in addition to the two the
paper already used (token-F1, keyword recall):

Answer quality:
    token_f1, keyword_recall, exact_match, faithfulness_lexical
Retrieval:
    recall_at_k, mrr, ndcg_at_k
SQL:
    result_sets_equal  (used for execution accuracy)
System-specific:
    routing_accuracy   (was the query sent to the correct pathway?)

All functions are pure and unit-tested in tests/test_metrics.py.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Iterable, List, Sequence, Set


# --------------------------------------------------------------- text utils ---
_ARTICLES = {"a", "an", "the"}


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = " ".join(w for w in text.split() if w not in _ARTICLES)
    return text.strip()


def _tokens(text: str) -> List[str]:
    return normalize_text(text).split()


# ------------------------------------------------------------ answer quality ---
def token_f1(pred: str, gold: str) -> float:
    """Token-level F1 (the paper's Eq. 2-3)."""
    p, g = _tokens(pred), _tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def keyword_recall(pred: str, keywords: Sequence[str]) -> float:
    """Fraction of required factual keywords present in the answer (Eq. 4)."""
    if not keywords:
        return 1.0
    hay = normalize_text(pred)
    hits = sum(1 for k in keywords if normalize_text(k) in hay)
    return hits / len(keywords)


def exact_match(pred: str, gold: str) -> float:
    """Normalised exact match (1.0 / 0.0)."""
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def faithfulness_lexical(answer: str, contexts: Iterable[str]) -> float:
    """Fraction of answer content words supported by the retrieved context.

    A lightweight, reproducible grounding proxy (R1.8).  For a stronger measure,
    swap in an LLM-judge (see WALKTHROUGH.md); this version needs no model.
    """
    ans = set(_tokens(answer))
    if not ans:
        return 1.0
    ctx: Set[str] = set()
    for c in contexts:
        ctx.update(_tokens(c))
    supported = sum(1 for w in ans if w in ctx)
    return supported / len(ans)


# ----------------------------------------------------------------- retrieval ---
def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 1.0
    topk = set(retrieved_ids[:k])
    return len(topk & relevant) / len(relevant)


def mrr(retrieved_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k], start=1):
        if rid in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ----------------------------------------------------------------------- SQL ---
def result_sets_equal(rows_a: List[List[Any]], rows_b: List[List[Any]],
                      order_matters: bool = False) -> bool:
    """Compare two SQL result sets (used for execution accuracy)."""
    def norm(rows):
        out = [tuple(str(v) for v in row) for row in rows]
        return out if order_matters else sorted(out)
    return norm(rows_a) == norm(rows_b)


# ----------------------------------------------------------- system-specific ---
def routing_accuracy(predicted: Sequence[str], gold: Sequence[str]) -> float:
    """Fraction of queries routed to the correct pathway (R1.9)."""
    if not gold:
        return 1.0
    correct = sum(1 for p, g in zip(predicted, gold) if p == g)
    return correct / len(gold)
