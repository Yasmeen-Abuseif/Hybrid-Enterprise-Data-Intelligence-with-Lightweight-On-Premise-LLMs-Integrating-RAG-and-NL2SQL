# Code Walkthrough (for a Beginner Researcher)

This document explains the project the way I'd explain it to a colleague sitting
next to me: what each file does, how a question flows through the system, and how
each part connects to a reviewer's comment. You do **not** need to be a software
engineer to follow it. Read it top to bottom once, then keep it open while you
explore the code.

---

## 1. The big idea in one paragraph

Enterprises have two kinds of information: **documents** (policies, reports —
unstructured) and **data** (spreadsheets, tables — structured). A single LLM is
bad at both at once. So we build **two specialists** — a RAG pipeline for
documents and an NL2SQL pipeline for data — and put a small, rule-based
**router** in front that reads each question and sends it to the right
specialist. Everything runs locally for privacy. That's the whole system.

---

## 2. How one question flows through the system

Take the question *"What is the total revenue per region?"*

1. **Frontend** (`frontend/app.py`) sends it to the backend `/ask` endpoint.
2. **Orchestrator** (`backend/orchestrator.py`) asks the **Router**.
3. **Router** (`backend/router.py`) sees the word *"total"* (an analytical
   keyword) and *"region"* (a schema term) → computes `score_sql = 0.5+ ≥ τ` →
   routes to **NL2SQL**.
4. **NL2SQL pipeline** (`backend/nl2sql/nl2sql_pipeline.py`):
   - **table selection** picks the `sales` table,
   - **SQL generation** asks the local LLM for a query and gets
     `SELECT region, SUM(revenue) ... GROUP BY region;`,
   - **executor** runs it against SQLite and gets the numbers,
   - **interpret** turns the rows into a sentence.
5. The answer plus the routing decision go back to the user.

For *"Explain the remote work policy"* the router instead sees *"explain"* and
*"policy"* (document cues) → routes to **RAG**, which embeds the question,
searches the vector store, reranks the best passages, and asks the LLM to answer
**using only those passages**.

If the router is unsure (an *ambiguous* question) or the chosen specialist finds
nothing, the orchestrator tries the **other** specialist once — this is the
**fallback recovery** mechanism.

---

## 3. File-by-file (in reading order)

### The settings
- **`config.py`** — one place for every number you might tune: the router weights
  (α, β, γ, τ, δ), the RAG hyperparameters (chunk size, overlap, Top-k, …), and
  the file paths. The paper quotes these; the experiments override them. Start
  here.

### The two helpers everything uses
- **`backend/llm_client.py`** — talks to LM Studio (a local server that speaks the
  same API as OpenAI). It has a **MOCK mode** that returns fake-but-deterministic
  answers so the whole project runs with no GPU. This is what lets the tests pass
  offline.
- **`backend/rag/embeddings.py`** — turns text into vectors (numbers) by calling
  the embedding model. RAG and table-selection both use it.

### The router (the star of the paper — Reviewer R1.2)
- **`backend/router.py`** — the deterministic decision function. Read the module
  docstring: it defines `score_sql(q) = α·kw + β·schema − γ·doc` and routes to SQL
  when `score_sql ≥ τ`. The function `route()` is a literal implementation of
  *Algorithm 1* in the paper. It returns not just the choice but *why* (which
  keywords fired, the confidence, whether it was ambiguous) — that transparency is
  the whole selling point of a rule-based router over a black-box LLM router.

### The RAG pipeline (documents)
- **`backend/rag/ingest.py`** — reads a PDF/txt into plain text (uses Docling if
  installed, else pypdf, else a plain read).
- **`backend/rag/chunking.py`** — splits the text into overlapping windows so a
  fact that straddles a paragraph boundary isn't lost. Chunk size/overlap are the
  hyperparameters Reviewer R1.4 asked us to justify.
- **`backend/rag/vector_store.py`** — stores the chunk vectors and finds the
  closest ones to a query (ANN search). Uses **LanceDB** if installed, otherwise a
  small **NumPy** store so it always works.
- **`backend/rag/rerank.py`** — a cross-encoder re-scores the top candidates more
  precisely. Can be switched off for the ablation (R1.15).
- **`backend/rag/rag_pipeline.py`** — glues the above into
  `embed → search → rerank → dedup → prompt → answer`, and returns the evidence
  it used (so we can measure retrieval quality).

### The NL2SQL pipeline (data)
- **`backend/nl2sql/ingest_tabular.py`** — loads a CSV/XLSX into SQLite,
  normalising column names (`"Total Sales ($)"` → `total_sales`) and inferring
  types.
- **`backend/nl2sql/schema_catalog.py`** — builds a catalog of tables, columns,
  types, synonyms, and foreign keys. This is the *grounding* that stops the model
  inventing column names, and it feeds the router's schema signal.
- **`backend/nl2sql/table_selection.py`** — picks the few relevant tables using
  word overlap **and** embedding similarity, then adds join-reachable tables
  (Reviewer R1.5: joins).
- **`backend/nl2sql/sql_generation.py`** — builds the prompt (schema + few-shot
  examples for aggregation/join/nested queries), asks the LLM, extracts the SQL,
  and **blocks anything that isn't a read-only SELECT** (safety).
- **`backend/nl2sql/executor.py`** — runs the SQL read-only, then turns the result
  into a sentence (with list-detection and an LLM fallback). On failure it returns
  a controlled message, never a crash.
- **`backend/nl2sql/nl2sql_pipeline.py`** — glues the above together.

### The glue
- **`backend/orchestrator.py`** — routes, runs the chosen pipeline, and applies
  the fallback. The flags `enable_schema_terms` and `enable_fallback` are exactly
  the two routing ablations in the paper.
- **`backend/workspace.py`** — each *workspace* is an isolated tenant (its own
  documents, vectors, and database) — the multi-tenant separation the paper
  describes.
- **`backend/main.py`** — the FastAPI web server; its endpoints match Table 1.
- **`frontend/app.py`** — the Streamlit chat UI; it shows the routing decision
  under every answer so the behaviour is transparent to the user.

---

## 4. The evaluation harness (this is what answers most reviewer points)

Think of `evaluation/` as a separate lab bench that *uses* the system above.

- **`metrics.py`** — every metric in one place. The two from the paper (token-F1,
  keyword recall) **plus** the ones Reviewer R1.8/R1.9 asked for: Exact Match,
  SQL execution accuracy, Recall@k, MRR, nDCG, faithfulness, and routing accuracy.
  Every function is small and unit-tested.
- **`stats.py`** — turns a list of per-question scores into a **95% confidence
  interval** (bootstrap) and compares two systems with a **paired significance
  test** (McNemar for correct/incorrect; Wilcoxon for continuous scores). This is
  Reviewer R1.10/R1.11.
- **`harness.py`** — small helpers: load the question set; build a self-contained
  **demo workspace** from the bundled example files so every runner works with
  zero setup.
- **`run_phase_a.py`** — reproduces the paper's Table 2 (model selection) but now
  with confidence intervals and routing accuracy.
- **`run_baseline.py`** — compares the **hybrid** system against **RAG-only**, a
  **model-based router** (an LLM picks the pathway), and a **DIN-SQL-style** text-to-SQL
  baseline (NL2SQL-only, decomposed prompting, no schema-aware selection). The
  model-router is the hybrid-vs-hybrid comparison Reviewer 2 (R2.2) asked for; the
  DIN-SQL row answers Reviewer R1.14.
- **`run_ablation.py`** — turns parts off one at a time (routing schema-terms,
  fallback, reranking, schema grounding, few-shot) **and swaps the embedding model**,
  measuring the drop each time — Reviewer R1.15.
- **`plots.py`** — reads the result CSVs and draws the bar charts **with 95% CI error
  bars**, saving PNGs to `results/` — Reviewer R1.11.
- **`sensitivity.py`** — re-indexes and re-runs across chunk size / overlap / Top-k
  / similarity to justify the hyperparameters — Reviewer R1.4.
- **`resource_monitor.py`** — samples CPU/RAM/GPU/VRAM/power → energy, plus storage
  and throughput — Reviewer R1.12.
- **`stress_test.py`** — fires many concurrent questions to find the breaking point
  — Reviewer R1.13.
- **`datasets/schema_stats.py`** — prints the dataset-statistics table — Reviewer
  R1.7.

Each runner prints a summary and writes a CSV to `results/`. The paper's
placeholders name which CSV to read.

---

## 5. How to reproduce the paper's numbers (real models)

1. Install LM Studio; load a chat model (e.g. Gemma-3N-E4B) and an embedding model.
2. `export MOCK_LLM=false` and set `LLM_MODEL` to the model you loaded.
3. Build a real workspace: upload your documents and CSVs through the Streamlit UI
   (or drop them in and call the `/index` and `/tabular/upload` endpoints).
4. Prepare your evaluation questions as JSONL (copy the format of
   `evaluation/datasets/questions.example.jsonl`, adding `gold_sql` for data
   questions and, if you have them, `relevant_ids` for retrieval metrics).
5. Run the harness in the order in `../03_system_modification_guidance.md` §16.
6. Paste the numbers from `results/*.csv` into the marked placeholders in the paper.

---

## 6. A tiny glossary

- **RAG** — Retrieval-Augmented Generation: find relevant text, then answer using it.
- **NL2SQL** — turn a natural-language question into a SQL query.
- **Embedding** — a list of numbers representing a piece of text's meaning.
- **ANN** — Approximate Nearest Neighbour: fast "find the most similar vectors".
- **Reranker** — a more accurate (but slower) second-pass scorer for candidates.
- **Schema** — the structure of a database (tables, columns, types).
- **Bootstrap CI** — a confidence interval estimated by resampling your data.
- **Ablation** — removing one component to measure how much it mattered.
- **MOCK mode** — offline fake LLM so the code runs without a real model.

---

## 7. If something breaks

- *`ModuleNotFoundError: fastapi`* — you only need FastAPI to run the web server;
  the evaluation harness and tests run without it.
- *Answers look nonsensical* — you are probably in MOCK mode. Set `MOCK_LLM=false`
  and start LM Studio.
- *`lancedb` not found* — that's fine; the NumPy vector store takes over
  automatically. Install `lancedb` for the production backend.
- *GPU metrics are `n/a`* — install `nvidia-ml-py` (pynvml) and run on a GPU
  machine; the code degrades gracefully otherwise.
