"""Retrieval: BM25, bge-m3 dense, hybrid (reciprocal rank fusion), optional reranker (E7b, E7c)."""

from __future__ import annotations

import hashlib
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .normalize import to_index_text
from .records import Chunk, RetrievedChunk
from .tokens import count_tokens

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion over ranked lists of item indices."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class BM25Index:
    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)


@lru_cache(maxsize=1)
def _embedder(model_name: str):
    """The embedding model, loaded once per process and shared by every variant of a run."""
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel(model_name, use_fp16=True)


class DenseIndex:
    """bge-m3 dense vectors of the chunks and the queries, cached on disk by content hash. The
    model is loaded only when a vector is missing, so a full cache needs no model and no GPU."""

    def __init__(self, texts: list[str], model_name: str, cache_dir: str | Path | None = None):
        self.model_name = model_name
        self.root = Path(cache_dir) / "embeddings" if cache_dir else None
        self.vecs = self._cached(hashlib.sha256((model_name + "\x1f".join(texts)).encode()).hexdigest()[:16], texts)

    def _cached(self, name: str, texts: list[str]) -> np.ndarray:
        path = self.root / f"{name}.npy" if self.root else None
        if path and path.exists():
            return np.load(path)
        vecs = self._encode(texts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
            with tmp.open("wb") as f:
                np.save(f, vecs)
            tmp.replace(path)
        return vecs

    def _encode(self, texts: list[str]) -> np.ndarray:
        v = np.asarray(_embedder(self.model_name).encode(texts, batch_size=16, max_length=8192)["dense_vecs"], dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)

    def scores(self, query: str) -> np.ndarray:
        name = "queries/" + hashlib.sha256(f"{self.model_name}\x1f{query}".encode()).hexdigest()[:16]
        return self.vecs @ self._cached(name, [query])[0]


class Retriever:
    def __init__(self, chunks: list[Chunk], cfg: dict[str, Any], cache_dir: str | Path | None = None):
        self.chunks = chunks
        self.cfg = cfg
        self.method = cfg["method"]
        texts = [to_index_text(c.text, c.meta.get("format", "markdown")) for c in chunks]
        # No text at all (e.g. a text-layer reader on scanned pages): no index, search finds nothing.
        self.bm25 = BM25Index(texts) if texts and self.method in ("bm25", "hybrid") else None
        self.dense = (DenseIndex(texts, cfg["dense_model"], cache_dir)
                      if texts and self.method in ("dense", "hybrid") else None)
        self.reranker = None
        if cfg.get("reranker"):
            from FlagEmbedding import FlagReranker

            self.reranker = FlagReranker(cfg["reranker"], use_fp16=True)
        self.doc_of = np.array([c.doc_id for c in chunks])

    def _ranked(self, scores: np.ndarray, allowed: np.ndarray, n: int) -> list[int]:
        idx = np.flatnonzero(allowed)
        order = idx[np.argsort(-scores[idx], kind="stable")]
        return order[:n].tolist()

    def search(self, query: str, doc_ids: list[str] | None = None, top_n: int | None = None) -> list[RetrievedChunk]:
        n = top_n or int(self.cfg.get("candidates", 50))
        allowed = np.isin(self.doc_of, doc_ids) if doc_ids else np.ones(len(self.chunks), dtype=bool)
        if not allowed.any():
            return []
        if self.method == "bm25":
            s = self.bm25.scores(query)
            ranked = [(i, float(s[i])) for i in self._ranked(s, allowed, n)]
        elif self.method == "dense":
            s = self.dense.scores(query)
            ranked = [(i, float(s[i])) for i in self._ranked(s, allowed, n)]
        elif self.method == "hybrid":
            lists = [self._ranked(self.bm25.scores(query), allowed, n), self._ranked(self.dense.scores(query), allowed, n)]
            ranked = rrf(lists, int(self.cfg.get("rrf_k", 60)))[:n]
        else:
            raise ValueError(f"unknown retrieval method {self.method!r}")
        if self.reranker and ranked:
            pairs = [[query, self.chunks[i].text] for i, _ in ranked]
            rs = self.reranker.compute_score(pairs, normalize=True)
            ranked = sorted(zip([i for i, _ in ranked], map(float, rs)), key=lambda kv: -kv[1])
        return [RetrievedChunk(self.chunks[i], s, r) for r, (i, s) in enumerate(ranked)]


def pack_budget(
    retrieved: list[RetrievedChunk], budget_tokens: int, counter: Callable[[str], int] = count_tokens
) -> list[RetrievedChunk]:
    """Take chunks in rank order while they fit the token budget (skip ones that do not)."""
    out, used = [], 0
    for rc in retrieved:
        t = counter(rc.chunk.text)
        if used + t <= budget_tokens:
            out.append(rc)
            used += t
    return out
