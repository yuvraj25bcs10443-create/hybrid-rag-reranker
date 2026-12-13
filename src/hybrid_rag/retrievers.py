"""Sparse (BM25), dense (SVD/LSA or optional FAISS/SBERT), and Hybrid RRF retrievers."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunker import DocumentChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


@dataclass(frozen=True)
class RetrievalHit:
    """Single retrieved chunk with rank and stage score."""

    chunk: DocumentChunk
    score: float
    rank: int


class BM25Retriever:
    """Sparse lexical retriever powered by BM25Okapi."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        corpus_tokens = [_tokenize(f"{c.title} {c.text}") for c in self.chunks]
        self._bm25 = BM25Okapi(corpus_tokens)

    def scores_for_query(self, query: str) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=float)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalHit]:
        scores = self.scores_for_query(query)
        order = np.argsort(-scores)[:top_k]
        return [
            RetrievalHit(chunk=self.chunks[idx], score=float(scores[idx]), rank=pos + 1)
            for pos, idx in enumerate(order)
        ]


class DenseVectorRetriever:
    """Dense cosine-similarity retriever over L2-normalized TF-IDF + SVD embeddings."""

    def __init__(self, chunks: Sequence[DocumentChunk], n_components: int = 48) -> None:
        self.chunks = list(chunks)
        texts = [f"{c.title}. {c.text}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        tfidf = self._vectorizer.fit_transform(texts)
        k = min(n_components, max(2, min(tfidf.shape) - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=42)
        dense = self._svd.fit_transform(tfidf)
        self._embeddings = normalize(dense, norm="l2")

    def scores_for_query(self, query: str) -> np.ndarray:
        q_tfidf = self._vectorizer.transform([query])
        q_dense = normalize(self._svd.transform(q_tfidf), norm="l2")
        return (self._embeddings @ q_dense.T).ravel()

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalHit]:
        scores = self.scores_for_query(query)
        order = np.argsort(-scores)[:top_k]
        return [
            RetrievalHit(chunk=self.chunks[idx], score=float(scores[idx]), rank=pos + 1)
            for pos, idx in enumerate(order)
        ]


class HybridRRFRetriever:
    """Combines BM25 and Dense retrievers using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        dense_components: int = 48,
        rrf_k: int = 30,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self.chunks = list(chunks)
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseVectorRetriever(self.chunks, n_components=dense_components)
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def retrieve(self, query: str, top_k: int = 10, candidate_pool: int = 25) -> list[RetrievalHit]:
        bm25_scores = self.bm25.scores_for_query(query)
        dense_scores = self.dense.scores_for_query(query)

        bm25_order = np.argsort(-bm25_scores)[:candidate_pool]
        dense_order = np.argsort(-dense_scores)[:candidate_pool]

        rrf_scores = np.zeros(len(self.chunks), dtype=float)
        for rank, idx in enumerate(bm25_order, start=1):
            rrf_scores[idx] += self.bm25_weight / (self.rrf_k + rank)
        for rank, idx in enumerate(dense_order, start=1):
            rrf_scores[idx] += self.dense_weight / (self.rrf_k + rank)

        order = np.argsort(-rrf_scores)[:top_k]
        return [
            RetrievalHit(chunk=self.chunks[idx], score=float(rrf_scores[idx]), rank=pos + 1)
            for pos, idx in enumerate(order)
        ]
