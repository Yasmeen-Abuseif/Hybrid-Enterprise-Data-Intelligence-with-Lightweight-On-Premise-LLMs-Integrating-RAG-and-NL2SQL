"""
Execute generated SQL against the workspace SQLite database and turn the result
set into a human-readable answer.

Safety: we re-check that the statement is a read-only SELECT and open the DB in
read-only mode, so a bad generation can never modify data.  If execution fails,
we return a controlled fallback message (never a stack trace to the user).
"""
from __future__ import annotations

import os
import sqlite3
import time
from typing import Dict, List

from backend.llm_client import llm
from backend.nl2sql.ingest_tabular import workspace_db_path
from backend.nl2sql.sql_generation import is_safe_select

_MAX_ROWS = 200


def execute_sql(workspace: str, sql: str) -> Dict:
    """Run ``sql`` read-only. Returns {success, columns, rows, error}."""
    if not is_safe_select(sql):
        return {"success": False, "columns": [], "rows": [],
                "error": "Rejected non-SELECT statement."}

    db_path = workspace_db_path(workspace)
    if not os.path.exists(db_path):
        return {"success": False, "columns": [], "rows": [],
                "error": "No structured data in this workspace."}

    # Open read-only so execution cannot mutate the database.
    uri = f"file:{db_path}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = [list(r) for r in cur.fetchmany(_MAX_ROWS)]
        conn.close()
        return {"success": True, "columns": columns, "rows": rows, "error": None}
    except Exception as exc:
        return {"success": False, "columns": [], "rows": [], "error": str(exc)}


def _looks_like_list(columns: List[str], rows: List[List]) -> bool:
    return len(columns) == 1 and len(rows) > 1


def interpret_result(query: str, result: Dict, use_llm: bool = True) -> str:
    """Convert a result set to natural language (list detection + LLM fallback)."""
    if not result["success"]:
        return (f"The query could not be resolved under the current schema "
                f"({result['error']}).")

    columns, rows = result["columns"], result["rows"]
    if not rows:
        return "The query executed successfully but returned no rows."

    # Single-column, multi-row -> a simple list.
    if _looks_like_list(columns, rows):
        items = ", ".join(str(r[0]) for r in rows[:50])
        return f"{columns[0]}: {items}"

    # Single scalar -> answer directly.
    if len(rows) == 1 and len(columns) == 1:
        return f"{columns[0]} = {rows[0][0]}"

    # Otherwise, optionally ask the LLM to phrase it; else render a small table.
    table_text = " | ".join(columns) + "\n" + "\n".join(
        " | ".join(str(v) for v in r) for r in rows[:20])
    if not use_llm:
        return table_text
    prompt = (f"Question: {query}\n\nSQL result (columns then rows):\n{table_text}\n\n"
              f"Write a short, factual answer to the question using only this result.")
    return llm.chat(prompt, system="You summarise SQL results faithfully.",
                    temperature=0.0, max_tokens=200)
