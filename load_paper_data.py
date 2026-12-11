"""
Load the generated paper dataset into a workspace.

Usage:
    source .venv/Scripts/activate
    python load_paper_data.py

This creates/indexes the 'paper' workspace from:
  paper_data/documents/  -> workspace documents + vector index
  paper_data/tables/     -> workspace SQLite database
"""
from __future__ import annotations

import os
import shutil

from backend.workspace import workspace_manager
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.ingest_tabular import ingest_tabular

ROOT = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = "paper"
DOC_SRC = os.path.join(ROOT, "paper_data", "documents")
TABLE_SRC = os.path.join(ROOT, "paper_data", "tables")


def main():
    workspace_manager.create(WORKSPACE)
    doc_dir = os.path.join(workspace_manager._path(WORKSPACE), "documents")
    os.makedirs(doc_dir, exist_ok=True)

    # Copy raw documents so dataset_stats can report sizes/words.
    for fname in os.listdir(DOC_SRC):
        src = os.path.join(DOC_SRC, fname)
        dst = os.path.join(doc_dir, fname)
        shutil.copy2(src, dst)

    # Index documents.
    rag = RAGPipeline(WORKSPACE)
    for fname in sorted(os.listdir(doc_dir)):
        path = os.path.join(doc_dir, fname)
        n = rag.index_document(path)
        print(f"Indexed {fname}: {n} chunks")

    # Ingest tables.
    for fname in sorted(os.listdir(TABLE_SRC)):
        path = os.path.join(TABLE_SRC, fname)
        summary = ingest_tabular(path, WORKSPACE)
        print(f"Ingested {fname}: {summary['rows']} rows, {len(summary['columns'])} columns")

    print(f"\nWorkspace '{WORKSPACE}' is ready.")


if __name__ == "__main__":
    main()
