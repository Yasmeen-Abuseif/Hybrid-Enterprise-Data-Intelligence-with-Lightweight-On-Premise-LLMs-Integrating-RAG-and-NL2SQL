"""
SQL generation via the local LLM, grounded in the selected schema.

The prompt includes:
  * the CREATE-TABLE-like schema context for the selected tables (with FK hints),
  * a few worked examples covering GROUP BY aggregation, a multi-table JOIN, and
    a nested subquery -- a light DIN-SQL-style decomposition [ref22] that helps
    small models get the hard cases right (R1.5).

We then extract and lightly validate the SQL (read-only, single statement).
"""
from __future__ import annotations

import re
from typing import Dict, List

from backend.llm_client import llm
from backend.nl2sql.schema_catalog import format_schema_for_prompt

_SYSTEM = (
    "You are a precise text-to-SQL engine for SQLite. "
    "Return ONE valid SQLite SELECT query and nothing else. "
    "Use only the tables and columns provided. Do not invent columns."
)

_FEWSHOT = """\
Examples:
-- Aggregation with grouping
Q: What is the total revenue per region?
SQL: SELECT region, SUM(revenue) AS total_revenue FROM sales GROUP BY region;
-- Multi-table join
Q: List each customer name with their order count.
SQL: SELECT c.name, COUNT(o.id) AS order_count
     FROM customers c JOIN orders o ON o.customer_id = c.id
     GROUP BY c.name;
-- Nested subquery
Q: Which products sold above the average order value?
SQL: SELECT product FROM orders
     WHERE amount > (SELECT AVG(amount) FROM orders);
"""

_FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|PRAGMA)\b",
                        re.IGNORECASE)


def _extract_sql(text: str) -> str:
    """Pull the SQL out of a model response (handles ```sql fences)."""
    fenced = re.search(r"```(?:sql)?\s*(.+?)```", text, re.IGNORECASE | re.DOTALL)
    sql = fenced.group(1) if fenced else text
    sql = sql.strip().rstrip(";").strip()
    # Keep only the first statement.
    sql = sql.split(";")[0].strip()
    return sql + ";"


def is_safe_select(sql: str) -> bool:
    """Allow only single read-only SELECT/WITH statements."""
    body = sql.strip().rstrip(";")
    if _FORBIDDEN.search(body):
        return False
    return bool(re.match(r"^\s*(SELECT|WITH)\b", body, re.IGNORECASE))


def build_prompt(query: str, catalog: Dict, tables: List[str],
                 use_fewshot: bool = True) -> str:
    schema_block = format_schema_for_prompt(catalog, tables)
    fewshot = f"{_FEWSHOT}\n\n" if use_fewshot else ""  # ablation: R1.15
    return (
        f"{fewshot}"
        f"Database schema (tables: {', '.join(tables)}):\n{schema_block}\n\n"
        f"Generate a SQLite SQL query for this question.\n"
        f"Q: {query}\nSQL:"
    )


def generate_sql(query: str, catalog: Dict, tables: List[str],
                 use_fewshot: bool = True) -> str:
    """Return a validated (read-only) SQL string, or '' if generation failed."""
    if not tables:
        return ""
    prompt = build_prompt(query, catalog, tables, use_fewshot=use_fewshot)
    raw = llm.chat(prompt, system=_SYSTEM, temperature=0.0, max_tokens=256)
    sql = _extract_sql(raw)
    return sql if is_safe_select(sql) else ""
