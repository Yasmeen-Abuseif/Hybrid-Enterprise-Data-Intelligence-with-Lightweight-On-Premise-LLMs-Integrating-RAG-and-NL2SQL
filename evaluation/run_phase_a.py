"""
Phase A -- model selection.

Runs the fixed question set through each agent on whatever model LM Studio is
serving (set LLM_MODEL), and reports, per agent:
    token-F1, keyword recall, latency, and (for NL2SQL) SQL execution accuracy
each with a bootstrap 95% CI (R1.10).  It also reports overall ROUTING ACCURACY
against the gold pathway labels (R1.9).

Usage:
    python -m evaluation.run_phase_a --model gemma-3n-e4b
Results are written to results/phase_a.csv (one block per run).
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List

from config import settings
from backend.router import route
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.nl2sql_pipeline import NL2SQLPipeline
from backend.nl2sql.executor import execute_sql
from backend.nl2sql.schema_catalog import build_catalog, schema_vocab
from evaluation import metrics as M
from evaluation.stats import bootstrap_ci, format_ci
from evaluation.retrieval_eval import gold_relevant_ids
from evaluation.harness import load_questions, build_demo_workspace, ensure_results_dir

RETRIEVAL_K = 5  # k for Recall@k and nDCG@k (R1.8)


def _exec_accuracy(workspace: str, pred_sql: str, gold_sql: str) -> float:
    if not pred_sql or not gold_sql:
        return 0.0
    pred = execute_sql(workspace, pred_sql)
    gold = execute_sql(workspace, gold_sql)
    if not (pred["success"] and gold["success"]):
        return 0.0
    return 1.0 if M.result_sets_equal(pred["rows"], gold["rows"]) else 0.0


def run(workspace: str, questions: List[Dict], model: str) -> Dict:
    rag = RAGPipeline(workspace)
    nl2sql = NL2SQLPipeline(workspace)
    vocab = schema_vocab(build_catalog(workspace))

    per_agent: Dict[str, Dict[str, List[float]]] = {
        "rag": {"f1": [], "kw": [], "lat": [], "recall": [], "mrr": [], "ndcg": []},
        "nl2sql": {"f1": [], "kw": [], "lat": [], "exec": []},
    }
    routed, gold_route = [], []

    for q in questions:
        agent = q["gold_agent"]
        gold_route.append(agent)
        routed.append(route(q["question"], vocab).agent)

        if agent == "rag":
            res = rag.answer(q["question"])
        else:
            res = nl2sql.answer(q["question"])

        per_agent[agent]["f1"].append(M.token_f1(res["answer"], q["gold_answer"]))
        per_agent[agent]["kw"].append(M.keyword_recall(res["answer"], q.get("keywords", [])))
        per_agent[agent]["lat"].append(res["latency_ms"])
        if agent == "nl2sql":
            per_agent[agent]["exec"].append(
                _exec_accuracy(workspace, res.get("sql", ""), q.get("gold_sql", "")))
        # Retrieval metrics (R1.8): only when the question gives gold substrings.
        if agent == "rag" and q.get("relevant_substrings"):
            gold = gold_relevant_ids(rag.store.all_records(), q["relevant_substrings"])
            retrieved = res.get("retrieved_ids", [])
            if gold:
                per_agent["rag"]["recall"].append(M.recall_at_k(retrieved, gold, RETRIEVAL_K))
                per_agent["rag"]["mrr"].append(M.mrr(retrieved, gold))
                per_agent["rag"]["ndcg"].append(M.ndcg_at_k(retrieved, gold, RETRIEVAL_K))

    summary = {"model": model,
               "routing_accuracy": M.routing_accuracy(routed, gold_route)}
    for agent, d in per_agent.items():
        if not d["f1"]:
            continue
        summary[agent] = {
            "n": len(d["f1"]),
            "f1": bootstrap_ci(d["f1"]),
            "keyword_recall": bootstrap_ci(d["kw"]),
            "latency_ms": bootstrap_ci(d["lat"]),
        }
        if agent == "nl2sql" and d["exec"]:
            summary[agent]["exec_accuracy"] = bootstrap_ci(d["exec"])
        if agent == "rag":
            if d.get("recall"):
                summary[agent]["recall_at_5"] = bootstrap_ci(d["recall"])
            if d.get("mrr"):
                summary[agent]["mrr"] = bootstrap_ci(d["mrr"])
            if d.get("ndcg"):
                summary[agent]["ndcg_at_5"] = bootstrap_ci(d["ndcg"])
    return summary


def _write_csv(summary: Dict, path: str) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["model", "agent", "n", "metric", "mean", "ci_lo", "ci_hi"])
        for agent in ("rag", "nl2sql"):
            if agent not in summary:
                continue
            block = summary[agent]
            for metric, val in block.items():
                if metric == "n":
                    continue
                mean, lo, hi = val
                w.writerow([summary["model"], agent, block["n"], metric,
                            f"{mean:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
        w.writerow([summary["model"], "all", "-", "routing_accuracy",
                    f"{summary['routing_accuracy']:.4f}", "", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="demo")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--model", default=settings.llm_model)
    args = ap.parse_args()

    build_demo_workspace(args.workspace)
    questions = load_questions(args.questions) if args.questions else load_questions()
    summary = run(args.workspace, questions, args.model)

    results_dir = ensure_results_dir()
    out = os.path.join(results_dir, "phase_a.csv")
    _write_csv(summary, out)

    print(f"\n=== Phase A summary (model={args.model}) ===")
    print(f"Routing accuracy: {summary['routing_accuracy']:.3f}")
    for agent in ("rag", "nl2sql"):
        if agent in summary:
            b = summary[agent]
            print(f"\n[{agent}] n={b['n']}")
            for k, v in b.items():
                if k == "n":
                    continue
                print(f"  {k:16s}: {format_ci(*v)}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
