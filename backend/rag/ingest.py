"""
Document ingestion: turn an uploaded file into clean text.

Preference order (all optional, imported lazily so the repo installs light):
  1. Docling   -- rich PDF/office parsing (as described in the paper);
  2. pypdf     -- lightweight PDF text extraction fallback;
  3. plain read -- for .txt / .md.

If none can parse a binary PDF, we raise a clear error instead of guessing.
"""
from __future__ import annotations

import os
from typing import List, Dict

from .chunking import chunk_document


def extract_text(path: str) -> str:
    """Extract raw text from a document at ``path``."""
    ext = os.path.splitext(path)[1].lower()

    if ext in {".txt", ".md", ".csv"}:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()

    if ext == ".pdf":
        # 1) Docling (best quality, matches the paper's description)
        try:
            from docling.document_converter import DocumentConverter  # type: ignore
            converter = DocumentConverter()
            result = converter.convert(path)
            return result.document.export_to_markdown()
        except Exception:
            pass
        # 2) pypdf fallback
        try:
            from pypdf import PdfReader  # type: ignore
            reader = PdfReader(path)
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Could not parse PDF '{path}'. Install docling or pypdf."
            ) from exc

    # Unknown types: try a best-effort text read.
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def ingest_document(path: str, workspace: str) -> List[Dict]:
    """Extract text and split into chunk records for a workspace."""
    doc_name = os.path.basename(path)
    text = extract_text(path)
    return chunk_document(text, workspace=workspace, doc_name=doc_name)
