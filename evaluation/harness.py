"""
Shared helpers for the evaluation runners: loading the question set and building
a self-contained demo workspace from the bundled example files, so every runner
works out-of-the-box (in MOCK mode) with no manual setup.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

from config import settings
from backend.workspace import workspace_manager
from backend.rag.rag_pipeline import RAGPipeline
from backend.nl2sql.ingest_tabular import ingest_tabular

_HERE = os.path.dirname(__file__)
DEFAULT_QUESTIONS = os.path.join(_HERE, "datasets", "questions.example.jsonl")
EXAMPLE_DOCS = os.path.join(_HERE, "datasets", "example_docs")
EXAMPLE_TABULAR = os.path.join(_HERE, "datasets", "example_tabular")


def load_questions(path: str = DEFAULT_QUESTIONS) -> List[Dict]:
    """Read a JSONL question set."""
    questions = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def build_demo_workspace(workspace: str = "demo", force: bool = False) -> str:
    """Ingest the bundled example doc(s) and dataset(s) into a workspace."""
    already = workspace_manager.exists(workspace) and not force
    workspace_manager.create(workspace)

    if not already:
        # Index example documents.
        rag = RAGPipeline(workspace)
        for fname in os.listdir(EXAMPLE_DOCS):
            rag.index_document(os.path.join(EXAMPLE_DOCS, fname))
        # Load example tabular data.
        for fname in os.listdir(EXAMPLE_TABULAR):
            ingest_tabular(os.path.join(EXAMPLE_TABULAR, fname), workspace)
    return workspace


def ensure_results_dir() -> str:
    os.makedirs(settings.results_dir, exist_ok=True)
    return settings.results_dir
