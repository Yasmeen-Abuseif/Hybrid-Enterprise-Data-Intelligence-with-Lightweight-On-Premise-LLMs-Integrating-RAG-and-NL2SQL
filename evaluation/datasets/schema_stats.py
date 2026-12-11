"""
Dataset statistics generator (Reviewer 1: R1.7).

Computes and prints (as a ready-to-paste markdown table) the statistics the
reviewer asked for: number of documents and their sizes, number of tables /
columns / rows, schema complexity (foreign keys), and the query distribution
by category.

Usage:
    python -m evaluation.datasets.schema_stats --workspace demo \
        --questions evaluation/datasets/questions.example.jsonl
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

from config import settings
from backend.nl2sql.schema_catalog import build_catalog
from evaluation.harness import load_questions, build_demo_workspace, ensure_results_dir


def document_stats(workspace: str):
    doc_dir = os.path.join(settings.workspaces_dir, workspace, "documents")
    docs = []
    if os.path.isdir(doc_dir):
        for f in os.listdir(doc_dir):
            path = os.path.join(doc_dir, f)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    words = len(fh.read().split())
            except Exception:
                words = 0
            docs.append((f, os.path.getsize(path), words))
    return docs


def schema_stats(workspace: str):
    catalog = build_catalog(workspace)
    rows = []
    for tname, tinfo in catalog.get("tables", {}).items():
        rows.append((tname, len(tinfo["columns"]), len(tinfo.get("foreign_keys", []))))
    return rows


def to_markdown(workspace: str, questions_path: str) -> str:
    docs = document_stats(workspace)
    tables = schema_stats(workspace)
    out = ["## Dataset Statistics\n"]

    out.append("### Documents\n")
    out.append("| Document | Size (bytes) | Approx. words |")
    out.append("|---|---:|---:|")
    for name, size, words in docs:
        out.append(f"| {name} | {size} | {words} |")
    out.append(f"| **Total** | — | **{sum(w for *_, w in docs)}** |\n")

    out.append("### Structured tables\n")
    out.append("| Table | #Columns | #Foreign keys |")
    out.append("|---|---:|---:|")
    for name, ncols, nfk in tables:
        out.append(f"| {name} | {ncols} | {nfk} |")
    out.append("")

    if questions_path and os.path.exists(questions_path):
        qs = load_questions(questions_path)
        dist = Counter(q["gold_agent"] for q in qs)
        out.append("### Query distribution\n")
        out.append("| Pathway | #Questions |")
        out.append("|---|---:|")
        for k, v in dist.items():
            out.append(f"| {k} | {v} |")
        out.append(f"| **Total** | **{len(qs)}** |\n")

    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="demo")
    ap.add_argument("--questions", default=None)
    args = ap.parse_args()

    build_demo_workspace(args.workspace)
    md = to_markdown(args.workspace, args.questions or
                     os.path.join(os.path.dirname(__file__), "questions.example.jsonl"))
    out = os.path.join(ensure_results_dir(), "dataset_stats.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
