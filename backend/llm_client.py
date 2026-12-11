"""
Thin client for a local, OpenAI-compatible LLM server (LM Studio).

Why a wrapper?  It gives us one place to (a) talk to LM Studio's /chat/completions
and /embeddings endpoints, and (b) provide a deterministic MOCK mode so the whole
project runs offline for learning and for the unit tests (no GPU / no server needed).

Set MOCK_LLM=false in the environment and start LM Studio to use real models.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import List, Optional

from config import settings

try:  # `requests` is only needed for real (non-mock) calls.
    import requests
except Exception:  # pragma: no cover - requests is in requirements.txt
    requests = None


class LLMClient:
    """Chat + embedding calls against an OpenAI-compatible endpoint."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 embedding_model: Optional[str] = None, mock: Optional[bool] = None):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.embedding_model = embedding_model or settings.embedding_model
        self.mock = settings.mock_llm if mock is None else mock

    # ---------------------------------------------------------------- chat ---
    def chat(self, prompt: str, system: Optional[str] = None,
             temperature: float = 0.0, max_tokens: int = 512) -> str:
        """Return the assistant's text for a single-turn prompt."""
        if self.mock:
            return self._mock_chat(prompt, system)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json=payload, timeout=settings.request_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    # ----------------------------------------------------------- embeddings ---
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one embedding vector per input text."""
        if self.mock:
            return [self._mock_embed(t) for t in texts]

        resp = requests.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={"model": self.embedding_model, "input": texts},
            timeout=settings.request_timeout_s,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    # --------------------------------------------------------------- mocks ---
    def _mock_embed(self, text: str) -> List[float]:
        """Deterministic pseudo-embedding: bag-of-hashed-words -> fixed dim.

        Not semantically meaningful, but stable and cosine-comparable, which is
        enough to exercise the retrieval/ranking code paths offline.
        """
        dim = settings.embedding_dim
        vec = [0.0] * dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _mock_chat(self, prompt: str, system: Optional[str]) -> str:
        """Very small rule-based stand-in used only in MOCK mode.

        It recognises the two prompt shapes the pipelines send:
          * a SQL-generation prompt  -> returns a plausible SELECT statement;
          * a grounded-answer prompt -> echoes a short answer from the context.
        """
        text = prompt.lower()
        if "generate a sqlite" in text or "sql query" in text or "```sql" in text:
            # Try to reuse a table name mentioned in the prompt.
            m = re.search(r"table[s]?\s*:\s*([a-z_][a-z0-9_]*)", text)
            table = m.group(1) if m else "data"
            return f"SELECT * FROM {table} LIMIT 5;"
        # Grounded answer: return the first sentence of provided context, if any.
        ctx = re.split(r"context:\s*", prompt, flags=re.IGNORECASE)
        if len(ctx) > 1:
            snippet = ctx[-1].strip().split("\n")[0][:240]
            return f"Based on the retrieved context: {snippet}"
        return "MOCK ANSWER: (enable a real model by setting MOCK_LLM=false)"


# Shared default client.
llm = LLMClient()
