"""
Workspace abstraction.

Each workspace is an isolated tenant with its own document store, vector index,
relational database, and (optionally) chat history -- the multi-tenant
separation described in the paper.  On disk:

    data/workspaces/<name>/
        documents/         uploaded PDFs / text
        vectors/           NumPy vector store (or lancedb/ for LanceDB)
        structured.sqlite  relational data
"""
from __future__ import annotations

import os
from typing import Dict, List

from config import settings


class WorkspaceManager:
    def __init__(self, root: str = None):
        self.root = root or settings.workspaces_dir
        os.makedirs(self.root, exist_ok=True)

    def _path(self, name: str) -> str:
        return os.path.join(self.root, name)

    def create(self, name: str) -> Dict:
        path = self._path(name)
        os.makedirs(os.path.join(path, "documents"), exist_ok=True)
        os.makedirs(os.path.join(path, "vectors"), exist_ok=True)
        return {"name": name, "created": True}

    def exists(self, name: str) -> bool:
        return os.path.isdir(self._path(name))

    def list(self) -> List[str]:
        return sorted(d for d in os.listdir(self.root)
                      if os.path.isdir(self._path(d)))

    def documents(self, name: str) -> List[str]:
        doc_dir = os.path.join(self._path(name), "documents")
        if not os.path.isdir(doc_dir):
            return []
        return sorted(os.listdir(doc_dir))

    def save_upload(self, name: str, filename: str, content: bytes) -> str:
        """Persist an uploaded file and return its path."""
        if not self.exists(name):
            self.create(name)
        subdir = "documents"
        dest = os.path.join(self._path(name), subdir, filename)
        with open(dest, "wb") as fh:
            fh.write(content)
        return dest


workspace_manager = WorkspaceManager()
