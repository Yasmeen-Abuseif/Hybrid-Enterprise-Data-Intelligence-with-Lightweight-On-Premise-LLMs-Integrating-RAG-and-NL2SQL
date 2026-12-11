"""
Structured-data ingestion: load CSV / XLSX files into a per-workspace SQLite DB.

Steps (matching the paper's NL2SQL description):
  * normalise header names (so 'Total Sales ($)' -> 'total_sales'),
  * infer a column type (INTEGER / REAL / TEXT) from the data,
  * write the rows into a relational table named after the file.

SQLite is used because it is file-based, dependency-free (Python stdlib), and
easy to ship on a workstation -- exactly the on-premise setting of the paper.
"""
from __future__ import annotations

import os
import re
import sqlite3
from typing import Dict, List

from config import settings


def normalise_header(name: str) -> str:
    """'Total Sales ($)' -> 'total_sales'."""
    name = str(name).strip().lower()
    name = re.sub(r"[^\w]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "col"


def _table_name_from_path(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    return normalise_header(base)


def workspace_db_path(workspace: str) -> str:
    d = os.path.join(settings.workspaces_dir, workspace)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "structured.sqlite")


def _read_table(path: str):
    """Return (columns, rows) from a CSV or XLSX file using pandas."""
    import pandas as pd  # imported lazily; in requirements.txt
    ext = os.path.splitext(path)[1].lower()
    if ext in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [normalise_header(c) for c in df.columns]
    return df


def ingest_tabular(path: str, workspace: str, table_name: str = None) -> Dict:
    """Load a tabular file into the workspace SQLite database.

    Returns a small summary: table name, row/column counts, and column types.
    """
    df = _read_table(path)
    table = table_name or _table_name_from_path(path)

    db_path = workspace_db_path(workspace)
    conn = sqlite3.connect(db_path)
    try:
        df.to_sql(table, conn, if_exists="replace", index=False)
        # Read back the inferred SQLite column types for the catalog.
        cur = conn.execute(f"PRAGMA table_info({table})")
        columns = [{"name": r[1], "type": r[2] or "TEXT"} for r in cur.fetchall()]
    finally:
        conn.commit()
        conn.close()

    return {
        "workspace": workspace,
        "table": table,
        "rows": int(df.shape[0]),
        "columns": columns,
    }
