"""Retrieval quality (Precision@k, Recall@k, MRR, nDCG) and answer faithfulness metrics."""

from __future__ import annotations

import math
import re
from typing import Sequence

from .chunker import DocumentChunk


def precision_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int = 5) -> float:
    top = list(retrieved_ids[:k])
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in gold_ids)
    return hits / len(top)


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in gold_ids)
    return hits / len(gold_ids)


def mrr_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int = 5) -> float:
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in gold_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int = 5) -> float:
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in gold_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _content_tokens(text: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or", "with"}
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in stop and len(t) > 1}


def check_faithfulness(
    answer: str,
    retrieved_chunks: Sequence[DocumentChunk],
    support_threshold: float = 0.45,
) -> dict[str, object]:
    """Verify sentence-level groundedness of a generated answer against retrieved chunks."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
    if not sentences:
        return {"faithfulness_score": 0.0, "supported_sentences": 0, "total_sentences": 0, "unsupported": []}

    chunk_token_sets = [_content_tokens(f"{c.title} {c.text}") for c in retrieved_chunks]
    supported = 0
    unsupported: list[str] = []

    for sent in sentences:
        s_toks = _content_tokens(sent)
        if not s_toks:
            supported += 1
            continue
        best_overlap = max(
            (len(s_toks & c_toks) / len(s_toks) for c_toks in chunk_token_sets),
            default=0.0,
        )
        if best_overlap >= support_threshold:
            supported += 1
        else:
            unsupported.append(sent)

    return {
        "faithfulness_score": round(supported / len(sentences), 4),
        "supported_sentences": supported,
        "total_sentences": len(sentences),
        "unsupported": unsupported,
    }
