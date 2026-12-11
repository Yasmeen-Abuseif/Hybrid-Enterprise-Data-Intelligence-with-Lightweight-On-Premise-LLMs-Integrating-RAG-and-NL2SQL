"""
Statistical significance utilities (Reviewer 1: R1.10 / R1.11).

Provides:
  * bootstrap_ci        -- 95% confidence interval for a metric mean;
  * bootstrap_ci_diff   -- CI for the paired difference between two systems;
  * mcnemar_test        -- exact test for paired correct/incorrect outcomes
                           (EM, execution accuracy, routing) -- no SciPy needed;
  * wilcoxon_test       -- signed-rank test for paired continuous metrics
                           (F1, recall); uses SciPy if available.

Report results as "mean [lo, hi]" and give p-values in comparison tables.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000,
                 alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    """Return (mean, lo, hi) using percentile bootstrap over the sample."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return (float(arr.mean()), lo, hi)


def bootstrap_ci_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                      alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    """CI for mean(a) - mean(b) on PAIRED samples (same questions)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.size == b.size, "paired samples must be equal length"
    diff = a - b
    return bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> Tuple[int, int, float]:
    """Exact McNemar test for paired binary outcomes.

    Returns (b, c, p_value) where b = A-correct & B-wrong, c = A-wrong & B-correct.
    Exact two-sided binomial p-value on the discordant pairs.
    """
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if (not x) and y)
    n = b + c
    if n == 0:
        return (b, c, 1.0)
    k = min(b, c)
    # two-sided exact binomial with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    p = min(1.0, 2 * tail)
    return (b, c, p)


def wilcoxon_test(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Wilcoxon signed-rank test for paired continuous metrics.

    Returns (statistic, p_value).  Requires SciPy; raises a clear error if
    unavailable so you can `pip install scipy`.
    """
    try:
        from scipy.stats import wilcoxon  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("wilcoxon_test needs SciPy: pip install scipy") from exc
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.allclose(a, b):
        return (0.0, 1.0)
    stat, p = wilcoxon(a, b)
    return (float(stat), float(p))


def format_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
