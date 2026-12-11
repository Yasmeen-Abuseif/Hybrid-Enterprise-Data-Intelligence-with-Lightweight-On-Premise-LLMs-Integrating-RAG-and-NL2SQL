"""Unit tests for the evaluation metrics and statistics (offline)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation import metrics as M
from evaluation.stats import bootstrap_ci, mcnemar_test


def test_token_f1_bounds():
    assert M.token_f1("the cat sat", "the cat sat") == 1.0
    assert M.token_f1("", "something") == 0.0
    assert 0.0 < M.token_f1("the cat sat on mat", "the cat ran") < 1.0


def test_keyword_recall():
    assert M.keyword_recall("revenue was 24000 in the north", ["24000", "north"]) == 1.0
    assert M.keyword_recall("no numbers here", ["24000"]) == 0.0


def test_exact_match_normalises():
    assert M.exact_match("The Answer.", "answer") == 1.0


def test_retrieval_metrics():
    retrieved = ["a", "b", "c", "d"]
    relevant = ["c"]
    assert M.recall_at_k(retrieved, relevant, 3) == 1.0
    assert M.recall_at_k(retrieved, relevant, 2) == 0.0
    assert round(M.mrr(retrieved, relevant), 3) == round(1 / 3, 3)
    assert 0.0 < M.ndcg_at_k(retrieved, relevant, 4) <= 1.0


def test_result_sets_equal_order_insensitive():
    a = [[1, "x"], [2, "y"]]
    b = [[2, "y"], [1, "x"]]
    assert M.result_sets_equal(a, b) is True
    assert M.result_sets_equal(a, [[1, "x"]]) is False


def test_routing_accuracy():
    assert M.routing_accuracy(["rag", "nl2sql"], ["rag", "nl2sql"]) == 1.0
    assert M.routing_accuracy(["rag", "rag"], ["rag", "nl2sql"]) == 0.5


def test_bootstrap_ci_reasonable():
    mean, lo, hi = bootstrap_ci([1.0, 1.0, 1.0, 1.0])
    assert mean == 1.0 and lo <= mean <= hi


def test_mcnemar_symmetry():
    b, c, p = mcnemar_test([True, True, False], [True, False, True])
    assert (b, c) == (1, 1)
    assert 0.0 <= p <= 1.0
