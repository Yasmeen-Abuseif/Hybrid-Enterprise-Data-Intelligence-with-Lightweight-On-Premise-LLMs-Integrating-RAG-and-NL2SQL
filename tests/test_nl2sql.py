"""
End-to-end NL2SQL test in MOCK mode: ingest a CSV, build the catalog, select
tables, generate SQL (mock), execute, and interpret -- all offline.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings
from backend.nl2sql.ingest_tabular import ingest_tabular
from backend.nl2sql.nl2sql_pipeline import NL2SQLPipeline
from backend.nl2sql.schema_catalog import build_catalog, schema_vocab


def _make_csv(path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("region,revenue\nNorth,100\nSouth,200\n")


def test_nl2sql_end_to_end(tmp_path, monkeypatch):
    # Point workspaces at a temp dir so the test is isolated.
    monkeypatch.setattr(settings, "workspaces_dir", str(tmp_path))
    csv_path = os.path.join(tmp_path, "sales.csv")
    _make_csv(csv_path)

    summary = ingest_tabular(csv_path, "ws")
    assert summary["table"] == "sales"
    assert summary["rows"] == 2

    catalog = build_catalog("ws")
    assert "sales" in catalog["tables"]
    vocab = schema_vocab(catalog)
    assert "revenue" in vocab and "region" in vocab

    pipe = NL2SQLPipeline("ws")
    result = pipe.answer("What is the total revenue per region?")
    # In MOCK mode the generator returns a valid SELECT that executes.
    assert result["sql"].lower().startswith("select")
    assert result["success"] is True


def test_header_normalisation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "workspaces_dir", str(tmp_path))
    csv_path = os.path.join(tmp_path, "Weird Name.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("Total Sales ($),Region Name\n10,North\n")
    summary = ingest_tabular(csv_path, "ws2")
    cols = [c["name"] for c in summary["columns"]]
    assert "total_sales" in cols and "region_name" in cols
