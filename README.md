# Hybrid Enterprise Intelligence (RAG + NL2SQL)

A fully on-premise enterprise assistant that answers questions across **unstructured
documents** (via Retrieval-Augmented Generation) and **structured data** (via
Natural-Language-to-SQL), unified by a **deterministic, schema-aware router**.
This repository is a clean-room reconstruction of the system described in the
paper, extended with an evaluation harness that produces the numbers the
reviewers asked for.

> **Runs offline out of the box.** `MOCK_LLM=true` (the default) uses a small
> deterministic stand-in for the LLM/embeddings, so you can install, run, and test
> everything without a GPU or LM Studio. Flip it to `false` for real models.

---

## 1. Quick start

```bash
# 1) create an environment and install core dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # optional deps degrade gracefully

# 2) run the offline test/demo harness (no server, no GPU)
python -m evaluation.run_phase_a          # model-selection metrics + CIs
python -m evaluation.run_baseline         # hybrid vs RAG-only vs model-router
python -m evaluation.run_ablation         # routing + component ablations

# 3) run the app (needs fastapi + a running LM Studio for real answers)
export MOCK_LLM=false                      # use real models
bash scripts/run_backend.sh                # FastAPI on :8000
bash scripts/run_frontend.sh               # Streamlit on :8501
```

To use real models, install **LM Studio**, load a chat model and an embedding
model, start its local server (default `http://localhost:1234/v1`), and set
`MOCK_LLM=false` (see `.env.example`).

---

## 2. Architecture

```
Browser ──HTTP──> Streamlit (frontend/app.py)
                     │ REST
                     ▼
              FastAPI (backend/main.py)
                     │
             Hybrid Orchestrator (backend/orchestrator.py)
                     │
        ┌────────────┴─────────────┐
   deterministic router      (fallback recovery)
   backend/router.py
        │                          │
   RAG pipeline               NL2SQL pipeline
   backend/rag/*              backend/nl2sql/*
   Docling→chunk→embed        schema catalog→table select→
   →LanceDB ANN→rerank        SQL gen→SQLite exec→interpret
        │                          │
        └──────── LM Studio (local LLM + embeddings) ─────────┘
```

The paper's Figures 1–4 correspond to: overall architecture (this diagram),
the RAG pipeline (`backend/rag/rag_pipeline.py`), the NL2SQL pipeline
(`backend/nl2sql/nl2sql_pipeline.py`), and the routing workflow
(`backend/router.py` + `backend/orchestrator.py`).

---

## 3. Repository map

```
config.py                 all tunable constants (router weights, RAG hyperparams)
backend/
  main.py                 FastAPI app (endpoints mirror Table 1 of the paper)
  router.py               deterministic schema-aware router (Algorithm 1)
  orchestrator.py         routing + fallback recovery (the /ask path)
  llm_client.py           LM Studio client + offline MOCK mode
  workspace.py            multi-tenant workspace storage
  models.py               pydantic request/response models
  rag/                    ingest, chunking, embeddings, vector_store, rerank, pipeline
  nl2sql/                 ingest_tabular, schema_catalog, table_selection,
                          sql_generation, executor, pipeline
evaluation/
  metrics.py              F1, keyword recall, EM, exec-accuracy, Recall@k, MRR, nDCG, faithfulness
  stats.py                bootstrap CIs, McNemar, Wilcoxon
  run_phase_a.py          model selection (Table 2) with CIs
  run_baseline.py         hybrid vs RAG-only vs model-based router (Table 5 / R2.2)
  run_ablation.py         routing + component ablations (Table 6 / R1.15)
  sensitivity.py          RAG hyperparameter sweep (R1.4)
  resource_monitor.py     CPU/RAM/GPU/VRAM/energy/throughput (Table 3 / R1.12)
  stress_test.py          concurrency stress test (Table 4 / R1.13)
  datasets/               example docs + data, question set, schema_stats (R1.7)
tests/                    offline unit tests (router, metrics, nl2sql)
scripts/                  run_backend.sh, run_frontend.sh
```

---

## 4. Which script answers which reviewer point

| Reviewer point | Command |
|---|---|
| R1.2 routing algorithm | `backend/router.py` (mirrors Algorithm 1) |
| R1.4 RAG sensitivity | `python -m evaluation.sensitivity` |
| R1.7 dataset statistics | `python -m evaluation.datasets.schema_stats` |
| R1.8 / R1.9 new metrics | built into `run_phase_a` / `run_baseline` (see `evaluation/metrics.py`); Recall@k/MRR/nDCG use each question's `relevant_substrings` |
| R1.10 significance | `evaluation/stats.py` (used by the runners) |
| R1.11 error-bar figures | `python -m evaluation.plots` (reads the result CSVs) |
| R1.12 deployment metrics | `python -m evaluation.resource_monitor` |
| R1.13 stress testing | `python -m evaluation.stress_test --levels 6 10 15 25 50` |
| R1.14 / R2.2 baselines | `python -m evaluation.run_baseline` |
| R1.15 ablations | `python -m evaluation.run_ablation` |

Every runner writes a CSV to `results/`. See `WALKTHROUGH.md` for a beginner-friendly,
file-by-file explanation and `../03_system_modification_guidance.md` for how each
result maps back into the paper.

---

## 5. Testing

```bash
pytest            # if pytest is installed
```
The tests in `tests/` run fully offline (MOCK mode) and cover the router, the
metrics, and an end-to-end NL2SQL flow.

---

## 6. Notes & honest limitations

- The **MOCK** LLM is a deterministic stand-in, not a real model — quality
  numbers under MOCK are meaningless; use it only to verify the *plumbing*. Run
  with real models (LM Studio) to reproduce paper-grade results.
- The **NumPy** vector store is an exact-search fallback for when LanceDB is not
  installed; install `lancedb` for the production ANN backend named in the paper.
- Public benchmarks (BIRD, Spider 2.0) are **not** bundled; point
  `run_baseline.py --questions <file>` at a JSONL you prepare in the same schema
  as `evaluation/datasets/questions.example.jsonl` (with `gold_sql`).
