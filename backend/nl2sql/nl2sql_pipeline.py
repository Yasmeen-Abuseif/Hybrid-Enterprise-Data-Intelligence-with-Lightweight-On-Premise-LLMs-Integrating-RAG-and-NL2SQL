"""
End-to-end Natural-Language-to-SQL pipeline (Fig. 3 of the paper):

    query -> (intent already decided by router) -> schema-aware table selection
          -> schema context assembly -> SQL generation -> SQLite execution
          -> list-detection / LLM interpretation -> answer

Returns the SQL, the raw result, the natural-language answer, success flag, and
latency, so the evaluation harness can compute execution accuracy and the
SQL-generation success rate (R1.8 / R1.9).
"""
from __future__ import annotations

import time
from typing import Dict, Optional

from backend.nl2sql.schema_catalog import build_catalog
from backend.nl2sql.table_selection import select_tables
from backend.nl2sql.sql_generation import generate_sql
from backend.nl2sql.executor import execute_sql, interpret_result


class NL2SQLPipeline:
    def __init__(self, workspace: str):
        self.workspace = workspace
        self.catalog = build_catalog(workspace)

    def refresh_catalog(self) -> None:
        self.catalog = build_catalog(self.workspace)

    def answer(self, query: str, use_schema_grounding: bool = True,
               use_embeddings: bool = True, max_tables: int = 2,
               use_fewshot: bool = True) -> Dict:
        t0 = time.time()

        if use_schema_grounding:
            tables = select_tables(query, self.catalog, max_tables=max_tables,
                                   use_embeddings=use_embeddings)
        else:
            # Ablation: hand the model ALL tables (no grounding).  R1.15.
            tables = list(self.catalog.get("tables", {}).keys())

        sql = generate_sql(query, self.catalog, tables, use_fewshot=use_fewshot)
        if not sql:
            return self._result(query, "", {"success": False, "columns": [],
                                "rows": [], "error": "No SQL generated"}, t0)

        result = execute_sql(self.workspace, sql)
        return self._result(query, sql, result, t0)

    def _result(self, query: str, sql: str, result: Dict, t0: float) -> Dict:
        answer = interpret_result(query, result)
        return {
            "agent": "nl2sql",
            "sql": sql,
            "success": result["success"],
            "columns": result.get("columns", []),
            "rows": result.get("rows", []),
            "answer": answer,
            "latency_ms": (time.time() - t0) * 1000.0,
        }
