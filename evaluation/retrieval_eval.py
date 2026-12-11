"""
Helper for retrieval-quality metrics (Reviewer 1: R1.8).

To score Recall@k / MRR / nDCG we need to know, for each question, which stored
chunks are the *correct* (relevant) ones. Rather than ask you to hand-write
chunk ids (which change whenever chunk size changes), you provide, per question,
a few short 'relevant_substrings' — phrases that only appear in a passage that
truly answers the question. This module then marks any chunk whose text contains
one of those phrases as relevant, giving the gold set the metrics need.
"""
from __future__ import annotations

from typing import Dict, List


def gold_relevant_ids(records: List[Dict], substrings: List[str]) -> List[str]:
    """Return the ids of all chunks whose text contains any gold substring."""
    subs = [s.lower() for s in substrings if s]
    if not subs:
        return []
    ids = []
    for r in records:
        text = (r.get("text") or "").lower()
        if any(s in text for s in subs):
            ids.append(r["id"])
    return ids
