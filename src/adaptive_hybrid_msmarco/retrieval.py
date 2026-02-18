"""BM25 and dense retrieval with score fusion."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from adaptive_hybrid_msmarco.text import tokenize


@dataclass
class RetrievalResult:
    doc_ids: list[str]
    scores: list[float]


class BM25Retriever:
    """BM25 lexical retriever using rank_bm25."""

    def __init__(
        self,
        doc_ids: list[str],
        texts: list[str],
        k1: float = 0.82,
        b: float = 0.68,
    ) -> None:
        self.doc_ids = doc_ids
        self.texts = texts
        self._tokenized = [tokenize(text) for text in texts]
        self._bm25 = BM25Okapi(self._tokenized, k1=k1, b=b)

    def retrieve(self, query_text: str, top_k: int) -> RetrievalResult:
        query_tokens = tokenize(query_text)
        scores = self._bm25.get_scores(query_tokens)
        top_k = min(top_k, len(scores))
        order = np.argsort(-scores)[:top_k]
        return RetrievalResult(
            doc_ids=[self.doc_ids[int(i)] for i in order],
            scores=[float(scores[int(i)]) for i in order],
        )

    def score_all(self, query_text: str) -> np.ndarray:
        return self._bm25.get_scores(tokenize(query_text)).astype(np.float32)


class DenseRetriever:
    """Brute-force dense retrieval over precomputed embeddings."""

    def __init__(
        self,
        doc_ids: list[str],
        embeddings: np.ndarray,
    ) -> None:
        self.doc_ids = doc_ids
        # Normalize embeddings for cosine similarity via dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self.embeddings = (embeddings / norms).astype(np.float32)

    def score_all(self, query_embedding: np.ndarray) -> np.ndarray:
        q = query_embedding.reshape(1, -1).astype(np.float32)
        q_norm = q / max(np.linalg.norm(q), 1e-8)
        return np.dot(self.embeddings, q_norm.T).flatten()

    def retrieve(
        self, query_embedding: np.ndarray, top_k: int
    ) -> RetrievalResult:
        scores = self.score_all(query_embedding)
        top_k = min(top_k, len(scores))
        order = np.argsort(-scores)[:top_k]
        return RetrievalResult(
            doc_ids=[self.doc_ids[int(i)] for i in order],
            scores=[float(scores[int(i)]) for i in order],
        )


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize scores to [0, 1]."""
    if scores.size == 0:
        return scores
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    if np.isclose(lo, hi):
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def blend_scores(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Blend BM25 and dense scores: alpha * BM25 + (1-alpha) * dense."""
    b = minmax_normalize(bm25_scores)
    d = minmax_normalize(dense_scores)
    return alpha * b + (1.0 - alpha) * d


def ranking_from_scores(
    doc_ids: list[str],
    scores: np.ndarray,
    top_k: int,
) -> RetrievalResult:
    top_k = min(top_k, len(scores))
    order = np.argsort(-scores)[:top_k]
    return RetrievalResult(
        doc_ids=[doc_ids[int(i)] for i in order],
        scores=[float(scores[int(i)]) for i in order],
    )
