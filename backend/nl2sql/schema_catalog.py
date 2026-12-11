"""
Schema catalog: the grounding mechanism for NL2SQL.

The catalog records, for every table, its columns, their types, an optional
human description, and simple synonyms derived from the column name.  It also
exposes:
  * ``schema_vocab``   -- the set of schema terms used by the deterministic
                          router's schema signal (R1.2);
  * ``table_document`` -- a short natural-language description of each table used
                          for embedding-based table selection (R1.5).

Foreign-key hints (from SQLite PRAGMA foreign_key_list) are captured so the SQL
generator can propose correct JOINs (R1.5: multi-table joins).
"""
from __future__ import annotations

import os
import re
import sqlite3
from typing import Dict, List, Set

from config import settings
from backend.nl2sql.ingest_tabular import workspace_db_path


def _synonyms(column: str) -> List[str]:
    """Cheap synonyms: the individual words of a snake_case column name."""
    return [w for w in re.split(r"_+", column) if w]


def build_catalog(workspace: str) -> Dict:
    """Introspect the workspace SQLite DB and return a schema catalog dict."""
    db_path = workspace_db_path(workspace)
    catalog: Dict = {"workspace": workspace, "tables": {}}
    if not os.path.exists(db_path):
        return catalog

    conn = sqlite3.connect(db_path)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            cols = []
            for r in conn.execute(f"PRAGMA table_info({t})"):
                col = {"name": r[1], "type": (r[2] or "TEXT").upper(),
                       "synonyms": _synonyms(r[1])}
                cols.append(col)
            fks = []
            for r in conn.execute(f"PRAGMA foreign_key_list({t})"):
                fks.append({"from": r[3], "to_table": r[2], "to_col": r[4]})
            catalog["tables"][t] = {"columns": cols, "foreign_keys": fks,
                                    "description": ""}
    finally:
        conn.close()
    return catalog


def schema_vocab(catalog: Dict) -> Set[str]:
    """All table names, column names, and synonyms (lower-cased)."""
    vocab: Set[str] = set()
    for tname, tinfo in catalog.get("tables", {}).items():
        vocab.add(tname.lower())
        for col in tinfo["columns"]:
            vocab.add(col["name"].lower())
            vocab.update(s.lower() for s in col.get("synonyms", []))
    return vocab


def table_document(tname: str, tinfo: Dict) -> str:
    """A one-line 'schema document' for embedding-based table selection."""
    col_names = ", ".join(c["name"] for c in tinfo["columns"])
    desc = tinfo.get("description") or ""
    return f"Table {tname} with columns: {col_names}. {desc}".strip()


def format_schema_for_prompt(catalog: Dict, tables: List[str]) -> str:
    """Render a CREATE-TABLE-like context block for the chosen tables."""
    lines = []
    for t in tables:
        tinfo = catalog["tables"].get(t)
        if not tinfo:
            continue
        cols = ", ".join(f"{c['name']} {c['type']}" for c in tinfo["columns"])
        lines.append(f"TABLE {t} ({cols})")
        for fk in tinfo.get("foreign_keys", []):
            lines.append(f"  FK: {t}.{fk['from']} -> {fk['to_table']}.{fk['to_col']}")
    return "\n".join(lines)
