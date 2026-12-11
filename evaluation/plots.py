"""
Figure generation with error bars (Reviewer 1: R1.11).

The evaluation runners write result CSVs (mean + 95% CI low/high per metric).
This module turns those CSVs into grouped bar charts WITH error bars, saving PNGs
into results/. That is exactly what the reviewer asked for: variability shown on
the figures, not just point estimates.

Usage (after running the evaluators so the CSVs exist):
    python -m evaluation.plots
It plots whichever of results/{phase_a,baseline,ablation}.csv are present.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend: save files, no display needed
import matplotlib.pyplot as plt

from config import settings


def _load(path: str, group_from) -> List[Dict]:
    """Read a result CSV into rows of {group, metric, mean, lo, hi}."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r.get("mean") or r.get("ci_lo") in (None, "",):
                continue  # skip rows without a usable CI (e.g. routing_accuracy)
            try:
                mean, lo, hi = float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"])
            except ValueError:
                continue
            rows.append({"group": group_from(r), "metric": r["metric"],
                         "mean": mean, "lo": lo, "hi": hi})
    return rows


def _grouped_bar(rows: List[Dict], title: str, out_path: str) -> None:
    """Draw grouped bars (x = groups, one bar series per metric) with error bars."""
    if not rows:
        return
    groups = sorted({r["group"] for r in rows})
    metrics = sorted({r["metric"] for r in rows})
    lookup: Dict[Tuple[str, str], Dict] = {(r["group"], r["metric"]): r for r in rows}

    x = np.arange(len(groups))
    width = 0.8 / max(1, len(metrics))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(groups)), 5))

    for i, metric in enumerate(metrics):
        means, err_lo, err_hi = [], [], []
        for g in groups:
            cell = lookup.get((g, metric))
            if cell:
                means.append(cell["mean"])
                err_lo.append(max(0.0, cell["mean"] - cell["lo"]))
                err_hi.append(max(0.0, cell["hi"] - cell["mean"]))
            else:
                means.append(0.0); err_lo.append(0.0); err_hi.append(0.0)
        ax.bar(x + i * width, means, width, yerr=[err_lo, err_hi],
               capsize=3, label=metric)

    ax.set_title(title)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    results = settings.results_dir
    jobs = [
        ("phase_a.csv", lambda r: f"{r['model']}/{r['agent']}", "Phase A: quality by model/agent (95% CI)"),
        ("baseline.csv", lambda r: r["method"], "Hybrid vs baselines (95% CI)"),
        ("ablation.csv", lambda r: r["variant"], "Ablation study (95% CI)"),
    ]
    made = 0
    for fname, group_from, title in jobs:
        path = os.path.join(results, fname)
        if os.path.exists(path):
            out = os.path.join(results, fname.replace(".csv", "_errorbars.png"))
            _grouped_bar(_load(path, group_from), title, out)
            made += 1
    if made == 0:
        print("No result CSVs found in results/. Run the evaluators first "
              "(e.g. python -m evaluation.run_baseline).")


if __name__ == "__main__":
    main()
