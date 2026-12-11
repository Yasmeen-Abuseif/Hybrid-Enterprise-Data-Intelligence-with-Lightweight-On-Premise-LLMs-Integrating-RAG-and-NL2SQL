"""Unit tests for the deterministic router (runs offline, no server needed)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.router import route


def test_analytical_query_routes_to_nl2sql():
    d = route("What is the total revenue per region?")
    assert d.agent == "nl2sql"
    assert d.score_sql >= 0.5


def test_document_query_routes_to_rag():
    d = route("Explain the remote work policy and its purpose")
    assert d.agent == "rag"
    assert d.score_sql < 0.5


def test_schema_terms_boost_sql_routing():
    # Without schema vocab the query is borderline; the schema term 'sales'
    # should push it towards the SQL pathway.
    q = "show me the sales figures"
    without = route(q)
    with_vocab = route(q, schema_vocab={"sales", "revenue", "region"})
    assert with_vocab.signals["schema"] >= without.signals["schema"]


def test_ambiguity_flag_present():
    d = route("summarize the total")   # mixes a doc cue and an analytical cue
    assert isinstance(d.ambiguous, bool)
    assert d.alternative() in {"rag", "nl2sql"}
