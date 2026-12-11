"""
Vector store with approximate nearest-neighbour (ANN) search.

Primary backend: LanceDB (as described in the paper).  If LanceDB is not
installed, we fall back to a small, persistent NumPy store so the project still
runs end-to-end (useful for learning and for CI).  Both backends expose the same
two methods -- ``add`` and ``search`` -- so nothing else in the codebase changes.

Complexity note (R1.1): a real ANN index (LanceDB IVF/HNSW) gives ~O(d log N)
search; the NumPy fallback is exact O(N d) and is meant for small/offline use.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from config import settings

try:
    import lancedb  # type: ignore
    _HAVE_LANCEDB = True
except Exception:
    _HAVE_LANCEDB = False


def _similarity(matrix: np.ndarray, vec: np.ndarray, metric: str) -> np.ndarray:
    if metric == "dot":
        return matrix @ vec
    # cosine (default)
    m_norm = np.linalg.norm(matrix, axis=1)
    v_norm = np.linalg.norm(vec) or 1.0
    m_norm[m_norm == 0] = 1.0
    return (matrix @ vec) / (m_norm * v_norm)


class NumpyVectorStore:
    """Exact-search fallback store, persisted per workspace under data/."""

    def __init__(self, workspace: str):
        self.workspace = workspace
        self.dir = os.path.join(settings.workspaces_dir, workspace, "vectors")
        os.makedirs(self.dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "records.json")
        self.vec_path = os.path.join(self.dir, "vectors.npy")
        self.records: List[Dict] = []
        self.vectors: Optional[np.ndarray] = None
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.meta_path) and os.path.exists(self.vec_path):
            with open(self.meta_path, "r", encoding="utf-8") as fh:
                self.records = json.load(fh)
            self.vectors = np.load(self.vec_path)

    def _save(self) -> None:
        with open(self.meta_path, "w", encoding="utf-8") as fh:
            json.dump(self.records, fh)
        if self.vectors is not None:
            np.save(self.vec_path, self.vectors)

    def add(self, records: List[Dict], embeddings: List[List[float]]) -> None:
        if not records:
            return
        new = np.asarray(embeddings, dtype=np.float32)
        self.vectors = new if self.vectors is None else np.vstack([self.vectors, new])
        self.records.extend(records)
        self._save()

    def search(self, query_vec: List[float], top_k: int = None,
               metric: str = None) -> List[Dict]:
        top_k = top_k or settings.retrieval_top_k
        metric = metric or settings.similarity_metric
        if self.vectors is None or len(self.records) == 0:
            return []
        sims = _similarity(self.vectors, np.asarray(query_vec, dtype=np.float32), metric)
        order = np.argsort(-sims)[:top_k]
        out = []
        for idx in order:
            rec = dict(self.records[int(idx)])
            rec["score"] = float(sims[int(idx)])
            out.append(rec)
        return out

    def all_records(self) -> List[Dict]:
        """Return every stored chunk record (id, text, metadata). Used by the
        retrieval-metrics evaluation to find gold-relevant chunks."""
        return [dict(r) for r in self.records]


class LanceVectorStore:
    """LanceDB-backed store (production backend named in the paper)."""

    def __init__(self, workspace: str):
        self.workspace = workspace
        db_path = os.path.join(settings.workspaces_dir, workspace, "lancedb")
        os.makedirs(db_path, exist_ok=True)
        self.db = lancedb.connect(db_path)
        self.table_name = "chunks"

    def add(self, records: List[Dict], embeddings: List[List[float]]) -> None:
        rows = []
        for rec, emb in zip(records, embeddings):
            row = dict(rec)
            row["vector"] = list(map(float, emb))
            rows.append(row)
        if self.table_name in self.db.table_names():
            self.db.open_table(self.table_name).add(rows)
        else:
            self.db.create_table(self.table_name, data=rows)

    def search(self, query_vec: List[float], top_k: int = None,
               metric: str = None) -> List[Dict]:
        top_k = top_k or settings.retrieval_top_k
        if self.table_name not in self.db.table_names():
            return []
        tbl = self.db.open_table(self.table_name)
        metric_name = "cosine" if (metric or settings.similarity_metric) == "cosine" else "dot"
        res = tbl.search(list(map(float, query_vec))).metric(metric_name).limit(top_k).to_list()
        for r in res:
            # LanceDB returns _distance; convert to a similarity-like score.
            r["score"] = -float(r.get("_distance", 0.0))
        return res

    def all_records(self) -> List[Dict]:
        """Return every stored chunk record. Used by retrieval-metrics eval."""
        if self.table_name not in self.db.table_names():
            return []
        rows = self.db.open_table(self.table_name).to_pandas().to_dict("records")
        for r in rows:
            r.pop("vector", None)
        return rows


def get_vector_store(workspace: str):
    """Factory: use LanceDB when available, otherwise the NumPy fallback."""
    use_lancedb = _HAVE_LANCEDB and os.getenv("USE_LANCEDB", "true").lower() in {"1", "true", "yes"}
    if use_lancedb:
        try:
            return LanceVectorStore(workspace)
        except Exception:
            pass
    return NumpyVectorStore(workspace)
