"""
Schema-aware table selection (R1.5).

Before generating SQL we shrink the schema to the few relevant tables.  This
reduces hallucinated table/column references and keeps the prompt small.

Selection combines two signals:
  1. lexical overlap between the query and each table's vocabulary, and
  2. embedding similarity between the query and each table's 'schema document'.
Selected tables are then expanded along foreign keys so multi-table JOINs remain
possible.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Set

from backend.nl2sql.schema_catalog import table_document
from backend.rag.embeddings import embedding_service


def _tokens(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def select_tables(query: str, catalog: Dict, max_tables: int = 2,
                  use_embeddings: bool = True) -> List[str]:
    """Return the most relevant table names for ``query``."""
    tables = catalog.get("tables", {})
    if not tables:
        return []
    q_tokens = _tokens(query)

    # Precompute query embedding once (optional).
    q_vec = embedding_service.embed_query(query) if use_embeddings else None

    scored = []
    for tname, tinfo in tables.items():
        vocab = {tname.lower()}
        for c in tinfo["columns"]:
            vocab.add(c["name"].lower())
            vocab.update(s.lower() for s in c.get("synonyms", []))
        lexical = len(q_tokens & vocab) / (len(vocab) or 1)

        semantic = 0.0
        if use_embeddings:
            doc_vec = embedding_service.embed_query(table_document(tname, tinfo))
            semantic = _cosine(q_vec, doc_vec)

        scored.append((tname, 0.5 * lexical + 0.5 * semantic))

    scored.sort(key=lambda x: x[1], reverse=True)
    chosen = [t for t, _ in scored[:max_tables]]

    # Expand along foreign keys so JOIN targets are available.
    expanded = set(chosen)
    for t in chosen:
        for fk in tables[t].get("foreign_keys", []):
            if fk["to_table"] in tables:
                expanded.add(fk["to_table"])
    return list(expanded)
