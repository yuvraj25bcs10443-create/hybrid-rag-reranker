"""Cross-feature pairwise/pointwise reranker over query-chunk interaction signals."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .chunker import DocumentChunk
from .retrievers import HybridRRFRetriever, RetrievalHit


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _bigrams(toks: list[str]) -> set[tuple[str, str]]:
    return set(zip(toks, toks[1:])) if len(toks) > 1 else set()


def extract_pair_features(
    query: str,
    chunk: DocumentChunk,
    bm25_norm: float,
    dense_sim: float,
    rrf_score: float,
) -> np.ndarray:
    """Compute query-document cross-interaction features for reranking."""
    q_toks = _tokens(query)
    q_set = set(q_toks)
    title_set = set(_tokens(chunk.title))
    body_toks = _tokens(chunk.text)
    body_set = set(body_toks)
    full_set = title_set | body_set

    unigram_cov = len(q_set & full_set) / max(1, len(q_set))
    title_cov = len(q_set & title_set) / max(1, len(q_set))
    bigram_cov = len(_bigrams(q_toks) & _bigrams(body_toks)) / max(1, len(_bigrams(q_toks)))
    exact_phrase = 1.0 if query.lower().strip() in chunk.text.lower() else 0.0

    # Minimum span window covering matched query tokens in chunk body
    positions = [idx for idx, tok in enumerate(body_toks) if tok in q_set]
    if len(positions) >= 2:
        span_density = len(set(body_toks[p] for p in positions)) / (positions[-1] - positions[0] + 1)
    elif len(positions) == 1:
        span_density = 0.25
    else:
        span_density = 0.0

    return np.array(
        [
            bm25_norm,
            dense_sim,
            rrf_score,
            unigram_cov,
            title_cov,
            bigram_cov,
            exact_phrase,
            span_density,
        ],
        dtype=float,
    )


class CrossFeatureReranker:
    """Learned second-stage reranker combining lexical, semantic, and positional cross-features."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(max_iter=500, random_state=42)
        self._fitted = False

    def _build_query_matrix(
        self,
        retriever: HybridRRFRetriever,
        query: str,
        candidates: Sequence[RetrievalHit],
    ) -> np.ndarray:
        idx_map = {c.chunk_id: i for i, c in enumerate(retriever.chunks)}
        bm25_all = retriever.bm25.scores_for_query(query)
        dense_all = retriever.dense.scores_for_query(query)
        bm25_max = max(float(np.max(bm25_all)), 1e-6)

        rows = []
        for hit in candidates:
            i = idx_map[hit.chunk.chunk_id]
            rows.append(
                extract_pair_features(
                    query=query,
                    chunk=hit.chunk,
                    bm25_norm=float(bm25_all[i] / bm25_max),
                    dense_sim=float(dense_all[i]),
                    rrf_score=float(hit.score),
                )
            )
        return np.vstack(rows)

    def fit(
        self,
        retriever: HybridRRFRetriever,
        train_queries: Sequence[tuple[str, set[str]]],
        candidate_pool: int = 20,
    ) -> "CrossFeatureReranker":
        x_blocks = []
        y_labels = []
        for query, gold_ids in train_queries:
            cands = retriever.retrieve(query, top_k=candidate_pool, candidate_pool=candidate_pool)
            x_blocks.append(self._build_query_matrix(retriever, query, cands))
            y_labels.extend(1 if h.chunk.chunk_id in gold_ids else 0 for h in cands)

        x_mat = np.vstack(x_blocks)
        y_vec = np.asarray(y_labels, dtype=int)
        x_scaled = self._scaler.fit_transform(x_mat)
        self._clf.fit(x_scaled, y_vec)
        self._fitted = True
        return self

    def rerank(
        self,
        retriever: HybridRRFRetriever,
        query: str,
        candidates: Sequence[RetrievalHit],
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        if not candidates:
            return []
        if not self._fitted:
            raise RuntimeError("CrossFeatureReranker must be fitted before calling rerank().")
        x_mat = self._build_query_matrix(retriever, query, candidates)
        probs = self._clf.predict_proba(self._scaler.transform(x_mat))[:, 1]
        order = np.argsort(-probs)[:top_k]
        return [
            RetrievalHit(chunk=candidates[idx].chunk, score=float(probs[idx]), rank=pos + 1)
            for pos, idx in enumerate(order)
        ]
