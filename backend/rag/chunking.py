"""
Document chunking with configurable size and overlap.

We split on word boundaries (a simple, language-agnostic proxy for tokens) and
keep a fraction of overlap between adjacent chunks so that a fact spanning a
paragraph boundary is not lost -- exactly the failure mode Barnett et al. [ref4]
describe.  Chunk size / overlap are the hyperparameters Reviewer 1 (R1.4) asked
us to justify; they are swept in evaluation/sensitivity.py.
"""
from __future__ import annotations

import re
from typing import Dict, List

from config import settings


def _clean(text: str) -> str:
    """Remove non-textual formatting noise while preserving sentence flow."""
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = None, overlap: float = None) -> List[str]:
    """Split ``text`` into overlapping word windows.

    Parameters
    ----------
    chunk_size : int
        Target number of words per chunk (defaults to config).
    overlap : float
        Fraction (0..1) of ``chunk_size`` repeated between neighbours.
    """
    chunk_size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap

    words = _clean(text).split()
    if not words:
        return []

    step = max(1, int(chunk_size * (1.0 - overlap)))
    chunks: List[str] = []
    for start in range(0, len(words), step):
        window = words[start:start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_document(text: str, workspace: str, doc_name: str,
                   chunk_size: int = None, overlap: float = None) -> List[Dict]:
    """Return chunk records carrying traceability metadata.

    Each record: {id, workspace, doc_name, position, text}.  Metadata supports
    citation/traceability and lets retrieval report *where* evidence came from.
    """
    pieces = chunk_text(text, chunk_size, overlap)
    records = []
    for i, piece in enumerate(pieces):
        records.append({
            "id": f"{workspace}::{doc_name}::{i}",
            "workspace": workspace,
            "doc_name": doc_name,
            "position": i,
            "text": piece,
        })
    return records
