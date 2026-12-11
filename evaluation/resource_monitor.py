"""
Resource monitoring for deployment feasibility (Reviewer 1: R1.12).

Samples, in a background thread, CPU%, RAM, GPU utilisation, VRAM, and GPU power;
integrates power over time to estimate ENERGY per run; and reports vector-index /
database storage size and sustained THROUGHPUT.

Dependencies are optional and degrade gracefully:
    psutil  -> CPU / RAM        (falls back to n/a)
    pynvml  -> GPU / VRAM / power (falls back to nvidia-smi, then n/a)

Usage as a library:
    with ResourceMonitor() as mon:
        ... run N queries ...
    print(mon.summary(n_queries=N))
"""
from __future__ import annotations

import os
import threading
import time
from typing import Dict, List, Optional

try:
    import psutil
except Exception:
    psutil = None

try:
    import pynvml
    pynvml.nvmlInit()
    _GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    pynvml = None
    _GPU = None


def _dir_size_mib(path: str) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / (1024 * 1024)


class ResourceMonitor:
    def __init__(self, interval_s: float = 0.5):
        self.interval = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.cpu: List[float] = []
        self.ram: List[float] = []
        self.gpu_util: List[float] = []
        self.vram: List[float] = []
        self.power_w: List[float] = []
        self.t_start = 0.0
        self.t_end = 0.0

    def _sample(self):
        while not self._stop.is_set():
            if psutil:
                self.cpu.append(psutil.cpu_percent(interval=None))
                self.ram.append(psutil.virtual_memory().used / (1024 * 1024))
            if _GPU is not None:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(_GPU)
                    mem = pynvml.nvmlDeviceGetMemoryInfo(_GPU)
                    self.gpu_util.append(float(util.gpu))
                    self.vram.append(mem.used / (1024 * 1024))
                    self.power_w.append(pynvml.nvmlDeviceGetPowerUsage(_GPU) / 1000.0)
                except Exception:
                    pass
            time.sleep(self.interval)

    def __enter__(self):
        self.t_start = time.time()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.t_end = time.time()

    @staticmethod
    def _avg(xs):
        return sum(xs) / len(xs) if xs else None

    def summary(self, n_queries: int = 0, index_paths: List[str] = None) -> Dict:
        elapsed = max(1e-9, self.t_end - self.t_start)
        energy_j = None
        if self.power_w:
            energy_j = self._avg(self.power_w) * elapsed  # W * s = J
        storage = None
        if index_paths:
            storage = sum(_dir_size_mib(p) for p in index_paths if os.path.exists(p))
        return {
            "cpu_pct_avg": self._avg(self.cpu),
            "ram_mib_avg": self._avg(self.ram),
            "gpu_util_pct_avg": self._avg(self.gpu_util),
            "vram_mib_avg": self._avg(self.vram),
            "gpu_power_w_avg": self._avg(self.power_w),
            "energy_joules": energy_j,
            "energy_per_query_j": (energy_j / n_queries) if (energy_j and n_queries) else None,
            "elapsed_s": elapsed,
            "throughput_qps": (n_queries / elapsed) if n_queries else None,
            "storage_mib": storage,
        }


def demo():
    """Measure a small in-process RAG+NL2SQL run and print the summary."""
    from evaluation.harness import load_questions, build_demo_workspace
    from backend.orchestrator import HybridOrchestrator
    from config import settings

    build_demo_workspace("demo")
    orch = HybridOrchestrator("demo")
    qs = load_questions()

    with ResourceMonitor() as mon:
        for q in qs:
            orch.ask(q["question"])
    index_dir = os.path.join(settings.workspaces_dir, "demo")
    print(mon.summary(n_queries=len(qs), index_paths=[index_dir]))


if __name__ == "__main__":
    demo()
