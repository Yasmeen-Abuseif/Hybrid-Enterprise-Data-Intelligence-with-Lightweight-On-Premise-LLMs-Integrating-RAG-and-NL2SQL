"""
RAG hyperparameter sensitivity analysis (Reviewer 1: R1.4).

Sweeps chunk size, overlap, retrieval depth (Top-k), and similarity metric,
re-indexing for each setting, and reports answer quality (token-F1, keyword
recall) per configuration.  This shows the chosen defaults are defensible rather
than arbitrary.

Usage:  python -m evaluation.sensitivity
Output: results/sensitivity.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import shutil
from typing import Dict, List

from config import settings
from backend.rag.rag_pipeline import RAGPipeline
from evaluation import metrics as M
from evaluation.harness import (load_questions, ensure_results_dir,
                                EXAMPLE_DOCS)

CHUNK_SIZES = [256, 512, 1024]
OVERLAPS = [0.0, 0.1, 0.2]
TOP_KS = [3, 5, 10]
SIMILARITIES = ["cosine", "dot"]


def _index_workspace(name: str, chunk: int, overlap: float,
                       doc_dir: str) -> None:
    """Fresh-index the chosen docs with a specific chunk configuration."""
    ws_dir = os.path.join(settings.workspaces_dir, name)
    if os.path.isdir(ws_dir):
        shutil.rmtree(ws_dir)          # start clean so configs never mix
    settings.chunk_size = chunk         # read by chunking at index time
    settings.chunk_overlap = overlap
    rag = RAGPipeline(name)
    for fname in os.listdir(doc_dir):
        rag.index_document(os.path.join(doc_dir, fname))


def run(questions_path: str = None, doc_dir: str = None) -> List[Dict]:
    questions = [q for q in load_questions(questions_path) if q["gold_agent"] == "rag"]
    doc_dir = doc_dir or EXAMPLE_DOCS
    # Remember defaults so we can restore them afterwards.
    saved = (settings.chunk_size, settings.chunk_overlap,
             settings.retrieval_top_k, settings.similarity_metric)

    rows: List[Dict] = []
    for chunk, overlap, top_k, sim in itertools.product(
            CHUNK_SIZES, OVERLAPS, TOP_KS, SIMILARITIES):
        name = f"sens_{chunk}_{int(overlap*100)}_{top_k}_{sim}"
        settings.similarity_metric = sim
        _index_workspace(name, chunk, overlap, doc_dir)
        rag = RAGPipeline(name)

        f1s, kws = [], []
        for q in questions:
            res = rag.answer(q["question"], top_k=top_k)
            f1s.append(M.token_f1(res["answer"], q["gold_answer"]))
            kws.append(M.keyword_recall(res["answer"], q.get("keywords", [])))
        rows.append({
            "chunk_size": chunk, "overlap": overlap, "top_k": top_k,
            "similarity": sim,
            "f1": sum(f1s) / len(f1s) if f1s else 0.0,
            "keyword_recall": sum(kws) / len(kws) if kws else 0.0,
        })
        # tidy the temp workspace
        shutil.rmtree(os.path.join(settings.workspaces_dir, name), ignore_errors=True)

    # restore defaults
    (settings.chunk_size, settings.chunk_overlap,
     settings.retrieval_top_k, settings.similarity_metric) = saved
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=None)
    ap.add_argument("--docs", default=None)
    args = ap.parse_args()
    rows = run(questions_path=args.questions, doc_dir=args.docs)
    out = os.path.join(ensure_results_dir(), "sensitivity.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["chunk_size", "overlap", "top_k",
                                           "similarity", "f1", "keyword_recall"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    best = max(rows, key=lambda r: r["f1"]) if rows else {}
    print(f"Swept {len(rows)} configurations. Best F1 config: {best}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
