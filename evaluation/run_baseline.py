"""
Baseline comparison (Reviewer 1: R1.14; Reviewer 2: R2.2).

Compares three methods on the same question set:
  * hybrid        -- deterministic router + fallback (the proposed system);
  * rag_only      -- force every query through RAG (the paper's baseline);
  * model_router  -- an LLM decides the pathway, then the SAME agents run
                     (a hybrid-vs-hybrid comparison isolating the router).

Reports token-F1, keyword recall, and SQL execution accuracy per method, each
with a bootstrap 95% CI, plus a PAIRED comparison (hybrid vs rag_only):
bootstrap CI of the F1 difference and an exact McNemar test on correctness.

Usage:  python -m evaluation.run_baseline [--questions FILE]
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List

from backend.router import route
from backend.orchestrator import HybridOrchestrator
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.nl2sql_pipeline import NL2SQLPipeline
from backend.nl2sql.executor import execute_sql
from backend.nl2sql.schema_catalog import build_catalog, schema_vocab
from backend.llm_client import llm
from evaluation import metrics as M
from evaluation.stats import bootstrap_ci, bootstrap_ci_diff, mcnemar_test, format_ci
from evaluation.harness import load_questions, build_demo_workspace, ensure_results_dir

CORRECT_F1 = 0.5  # threshold for "correct" on free-text (RAG) answers


def _exec_acc(ws: str, pred_sql: str, gold_sql: str) -> float:
    if not pred_sql or not gold_sql:
        return 0.0
    p, g = execute_sql(ws, pred_sql), execute_sql(ws, gold_sql)
    if not (p["success"] and g["success"]):
        return 0.0
    return 1.0 if M.result_sets_equal(p["rows"], g["rows"]) else 0.0


def _model_router_answer(ws: str, orch: HybridOrchestrator, q: str) -> Dict:
    """LLM chooses DATA vs DOCUMENT, then the matching agent runs."""
    verdict = llm.chat(
        f"Classify the question as DATA (needs a database/tabular computation) or "
        f"DOCUMENT (needs reading text). Answer with one word.\nQ: {q}\nAnswer:",
        system="You are an intent classifier.", max_tokens=4).upper()
    if "DATA" in verdict:
        agent = "nl2sql"
    elif "DOCUMENT" in verdict:
        agent = "rag"
    else:  # MOCK / unclear -> fall back to the deterministic signal so it runs
        agent = route(q, schema_vocab(build_catalog(ws))).agent
    res = orch.nl2sql.answer(q) if agent == "nl2sql" else orch.rag.answer(q)
    return res


def _score(res: Dict, q: Dict, ws: str) -> Dict:
    f1 = M.token_f1(res.get("answer", ""), q["gold_answer"])
    kw = M.keyword_recall(res.get("answer", ""), q.get("keywords", []))
    if q["gold_agent"] == "nl2sql":
        correct = _exec_acc(ws, res.get("sql", ""), q.get("gold_sql", "")) == 1.0
        exec_ok = 1.0 if correct else 0.0
    else:
        correct = f1 >= CORRECT_F1
        exec_ok = None
    return {"f1": f1, "kw": kw, "correct": correct, "exec": exec_ok}


def run(ws: str, questions: List[Dict]) -> Dict:
    orch = HybridOrchestrator(ws)
    rag_only = RAGPipeline(ws)

    scores = {m: [] for m in ("hybrid", "rag_only", "model_router", "din_sql")}
    for q in questions:
        qs = q["question"]
        scores["hybrid"].append(_score(orch.ask(qs), q, ws))
        scores["rag_only"].append(_score(rag_only.answer(qs), q, ws))
        scores["model_router"].append(_score(_model_router_answer(ws, orch, qs), q, ws))
        # DIN-SQL-style baseline (R1.14): NL2SQL-only, decomposed few-shot prompting,
        # WITHOUT schema-aware table selection -- isolates "prompting alone".
        scores["din_sql"].append(_score(
            orch.nl2sql.answer(qs, use_schema_grounding=False, use_fewshot=True), q, ws))

    out = {"methods": {}}
    for m, rows in scores.items():
        out["methods"][m] = {
            "f1": bootstrap_ci([r["f1"] for r in rows]),
            "keyword_recall": bootstrap_ci([r["kw"] for r in rows]),
            "accuracy": bootstrap_ci([1.0 if r["correct"] else 0.0 for r in rows]),
        }
        execs = [r["exec"] for r in rows if r["exec"] is not None]
        if execs:
            out["methods"][m]["sql_exec_accuracy"] = bootstrap_ci(execs)

    # Paired hybrid vs rag_only
    hy = scores["hybrid"]; ro = scores["rag_only"]
    out["hybrid_vs_rag_only"] = {
        "f1_diff": bootstrap_ci_diff([r["f1"] for r in hy], [r["f1"] for r in ro]),
        "mcnemar": mcnemar_test([r["correct"] for r in hy], [r["correct"] for r in ro]),
    }
    return out


def _print(out: Dict) -> None:
    print("\n=== Baseline comparison ===")
    for m, block in out["methods"].items():
        print(f"\n[{m}]")
        for k, v in block.items():
            print(f"  {k:18s}: {format_ci(*v)}")
    d = out["hybrid_vs_rag_only"]
    print("\n[hybrid - rag_only]")
    print(f"  F1 difference   : {format_ci(*d['f1_diff'])}")
    b, c, p = d["mcnemar"]
    print(f"  McNemar (b={b}, c={c}) p={p:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="demo")
    ap.add_argument("--questions", default=None)
    args = ap.parse_args()

    build_demo_workspace(args.workspace)
    questions = load_questions(args.questions) if args.questions else load_questions()
    out = run(args.workspace, questions)
    _print(out)

    results = ensure_results_dir()
    path = os.path.join(results, "baseline.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "metric", "mean", "ci_lo", "ci_hi"])
        for m, block in out["methods"].items():
            for k, v in block.items():
                w.writerow([m, k, f"{v[0]:.4f}", f"{v[1]:.4f}", f"{v[2]:.4f}"])
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
