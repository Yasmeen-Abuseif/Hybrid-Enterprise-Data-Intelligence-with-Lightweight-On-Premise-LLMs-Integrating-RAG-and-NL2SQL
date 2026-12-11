"""
Ablation study (Reviewer 1: R1.15).

Two groups of ablations, each reported against its own control:

  ROUTING ablations (via the orchestrator's /ask path):
    control_routed      -- full deterministic routing + fallback
    no_schema_terms     -- router uses lexical cues only (Ablation A)
    no_fallback         -- disable fallback recovery (Ablation B)

  COMPONENT ablations (run each question on its gold agent, one part removed):
    control_gold        -- full pipeline
    no_rerank           -- skip the cross-encoder reranker (RAG)
    no_schema_grounding -- give the model all tables (NL2SQL)
    no_fewshot          -- remove few-shot SQL exemplars (NL2SQL)

For each variant we report accuracy, token-F1, and keyword recall (with CIs) and
the delta vs the matching control.

Usage:  python -m evaluation.run_ablation
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from typing import Callable, Dict, List

from config import settings
from backend.orchestrator import HybridOrchestrator
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.executor import execute_sql
from evaluation import metrics as M
from evaluation.stats import bootstrap_ci, format_ci
from evaluation.harness import (load_questions, build_demo_workspace,
                                ensure_results_dir, EXAMPLE_DOCS)

CORRECT_F1 = 0.5


def _exec_acc(ws, pred_sql, gold_sql):
    if not pred_sql or not gold_sql:
        return False
    p, g = execute_sql(ws, pred_sql), execute_sql(ws, gold_sql)
    return p["success"] and g["success"] and M.result_sets_equal(p["rows"], g["rows"])


def _score(res: Dict, q: Dict, ws: str):
    f1 = M.token_f1(res.get("answer", ""), q["gold_answer"])
    kw = M.keyword_recall(res.get("answer", ""), q.get("keywords", []))
    if q["gold_agent"] == "nl2sql":
        correct = _exec_acc(ws, res.get("sql", ""), q.get("gold_sql", ""))
    else:
        correct = f1 >= CORRECT_F1
    return f1, kw, correct


def _aggregate(rows):
    return {
        "n": len(rows),
        "accuracy": bootstrap_ci([1.0 if r[2] else 0.0 for r in rows]),
        "f1": bootstrap_ci([r[0] for r in rows]),
        "keyword_recall": bootstrap_ci([r[1] for r in rows]),
    }


def _run_variant(ws: str, questions: List[Dict], run_q: Callable[[Dict], Dict]) -> Dict:
    return _aggregate([_score(run_q(q), q, ws) for q in questions])


def _embedding_swap(ws: str, questions: List[Dict], orch: HybridOrchestrator,
                    alt_model: str, doc_dir: str) -> Dict:
    """Ablation (R1.15): re-index the documents with a DIFFERENT embedding model
    and re-evaluate. Only retrieval (RAG) is affected, so NL2SQL questions reuse
    the normal pipeline. NOTE: in MOCK mode the mock embeddings ignore the model
    name, so this row matches the control; a real alternate model shows the effect.
    """
    saved = settings.embedding_model
    settings.embedding_model = alt_model
    name = "abl_embed_swap"
    ws_dir = os.path.join(settings.workspaces_dir, name)
    if os.path.isdir(ws_dir):
        shutil.rmtree(ws_dir)
    rag = RAGPipeline(name)
    for fname in os.listdir(doc_dir):
        rag.index_document(os.path.join(doc_dir, fname))

    rows = []
    for q in questions:
        if q["gold_agent"] == "rag":
            res = rag.answer(q["question"])
        else:
            res = orch.nl2sql.answer(q["question"])
        rows.append(_score(res, q, ws))

    settings.embedding_model = saved
    shutil.rmtree(ws_dir, ignore_errors=True)
    return _aggregate(rows)


def run(ws: str, questions: List[Dict], **kwargs) -> Dict:
    orch = HybridOrchestrator(ws)

    def routed(**kw):
        return lambda q: orch.ask(q["question"], **kw)

    def gold(**kw):
        def _f(q):
            if q["gold_agent"] == "nl2sql":
                return orch.nl2sql.answer(q["question"],
                                          use_schema_grounding=kw.get("grounding", True),
                                          use_fewshot=kw.get("fewshot", True))
            return orch.rag.answer(q["question"], use_reranker=kw.get("rerank", True))
        return _f

    variants = {
        # routing group
        "control_routed": routed(enable_fallback=True, enable_schema_terms=True),
        "no_schema_terms": routed(enable_fallback=True, enable_schema_terms=False),
        "no_fallback": routed(enable_fallback=False, enable_schema_terms=True),
        # component group
        "control_gold": gold(),
        "no_rerank": gold(rerank=False),
        "no_schema_grounding": gold(grounding=False),
        "no_fewshot": gold(fewshot=False),
    }
    doc_dir = kwargs.get("doc_dir") or EXAMPLE_DOCS
    results = {name: _run_variant(ws, questions, fn) for name, fn in variants.items()}
    results["embedding_swap"] = _embedding_swap(
        ws, questions, orch, os.getenv("EMBED_SWAP_MODEL", "alternate-embedding-model"),
        doc_dir=doc_dir)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="demo")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--docs", default=None)
    args = ap.parse_args()

    build_demo_workspace(args.workspace)
    questions = load_questions(args.questions) if args.questions else load_questions()
    results = run(args.workspace, questions, doc_dir=args.docs)

    print("\n=== Ablation study ===")
    for name, block in results.items():
        print(f"\n[{name}] n={block['n']}")
        for k in ("accuracy", "f1", "keyword_recall"):
            print(f"  {k:16s}: {format_ci(*block[k])}")

    out = os.path.join(ensure_results_dir(), "ablation.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "metric", "mean", "ci_lo", "ci_hi"])
        for name, block in results.items():
            for k in ("accuracy", "f1", "keyword_recall"):
                v = block[k]
                w.writerow([name, k, f"{v[0]:.4f}", f"{v[1]:.4f}", f"{v[2]:.4f}"])
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
