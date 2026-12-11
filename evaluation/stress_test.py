"""
Concurrency stress test (Reviewer 1: R1.13).

Fires the question set at increasing concurrency levels and reports, per level:
success rate, throughput, and P50/P95/P99 latency -- so you can extend Table 4
well beyond 6/10/15 users and locate the bottleneck.

Two modes:
  * in-process (default): drives HybridOrchestrator directly with a thread pool
    -- runs anywhere, no server needed (great in MOCK mode);
  * HTTP (--url http://localhost:8000): hits the real /ask endpoint under load.

Usage:
    python -m evaluation.stress_test --levels 6 10 15 25 50
    python -m evaluation.stress_test --url http://localhost:8000 --workspace demo
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from evaluation.harness import load_questions, build_demo_workspace, ensure_results_dir


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = int(round((pct / 100.0) * (len(s) - 1)))
    return s[k]


def _make_worker(url, workspace, orch):
    if url:
        import requests

        def call(question):
            t0 = time.time()
            try:
                r = requests.post(f"{url}/workspaces/{workspace}/ask",
                                  json={"query": question}, timeout=180)
                ok = r.status_code == 200
            except Exception:
                ok = False
            return ok, (time.time() - t0) * 1000.0
    else:
        def call(question):
            t0 = time.time()
            try:
                orch.ask(question)
                ok = True
            except Exception:
                ok = False
            return ok, (time.time() - t0) * 1000.0
    return call


def run_level(call, questions: List[Dict], concurrency: int,
              total_requests: int) -> Dict:
    reqs = [questions[i % len(questions)]["question"] for i in range(total_requests)]
    latencies, successes = [], 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(call, q) for q in reqs]
        for f in as_completed(futures):
            ok, ms = f.result()
            successes += 1 if ok else 0
            latencies.append(ms)
    elapsed = time.time() - t0
    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "success_rate": successes / total_requests if total_requests else 0.0,
        "throughput_rps": total_requests / elapsed if elapsed else 0.0,
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "p99_ms": _percentile(latencies, 99),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, default=[6, 10, 15, 25, 50])
    ap.add_argument("--requests-per-level", type=int, default=60)
    ap.add_argument("--workspace", default="demo")
    ap.add_argument("--url", default=None, help="If set, stress the HTTP API instead")
    args = ap.parse_args()

    orch = None
    if not args.url:
        from backend.orchestrator import HybridOrchestrator
        build_demo_workspace(args.workspace)
        orch = HybridOrchestrator(args.workspace)

    questions = load_questions()
    call = _make_worker(args.url, args.workspace, orch)

    rows = [run_level(call, questions, c, args.requests_per_level) for c in args.levels]

    print("\n=== Stress test ===")
    print(f"{'conc':>5} {'succ':>6} {'rps':>7} {'p50':>8} {'p95':>8} {'p99':>8}")
    for r in rows:
        print(f"{r['concurrency']:>5} {r['success_rate']:>6.2f} "
              f"{r['throughput_rps']:>7.2f} {r['p50_ms']:>8.0f} "
              f"{r['p95_ms']:>8.0f} {r['p99_ms']:>8.0f}")

    out = os.path.join(ensure_results_dir(), "stress.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
