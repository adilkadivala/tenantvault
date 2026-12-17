"""Embedding + cross-encoder models.

Default: fastembed (ONNX Runtime, CPU) with BAAI/bge-small-en-v1.5 (384-d).
Why: Claude has no embedding endpoint; a local ONNX model means no second vendor key, no
per-token embedding bill on a public demo, tenant text never leaves the process, and the
image stays small (no torch). Trade-off: lower quality than voyage-3 on hard domains, and
ingestion is CPU-bound. Swapping providers means re-embedding every tenant (the vector space
changes), so the model name is a config value, not a per-request choice.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from functools import lru_cache

import numpy as np
from langchain_core.embeddings import Embeddings

from app.config import get_settings


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embedder. Tests only: no model download."""

    def __init__(self, dim: int):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = float(np.linalg.norm(v)) or 1.0
        return (v / n).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings adapter over fastembed. Uses the model's query/passage prefixes."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


@lru_cache
def get_embedder() -> Embeddings:
    s = get_settings()
    if s.embedding_provider == "hash":
        return HashEmbeddings(s.embedding_dim)
    return FastEmbedEmbeddings(s.embedding_model)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    return await asyncio.to_thread(get_embedder().embed_documents, texts)


async def embed_query(text: str) -> list[float]:
    return await asyncio.to_thread(get_embedder().embed_query, text)


@lru_cache
def _cross_encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=get_settings().cross_encoder_model)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


async def cross_encode(query: str, passages: list[str]) -> list[float]:
    """Relevance in [0, 1] for each passage (sigmoid of the ms-marco logit)."""
    if not passages:
        return []
    scores = await asyncio.to_thread(lambda: list(_cross_encoder().rerank(query, passages, batch_size=16)))
    return [_sigmoid(float(s)) for s in scores]


def warmup() -> None:
    s = get_settings()
    get_embedder().embed_query("warmup")
    if s.reranker == "cross-encoder":
        list(_cross_encoder().rerank("warmup", ["warmup"]))
