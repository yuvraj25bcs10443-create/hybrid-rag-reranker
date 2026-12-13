"""Hybrid BM25 + dense retrieval, RRF fusion, reranking, and faithfulness evaluation."""

from .chunker import DocumentChunk, chunk_document
from .metrics import check_faithfulness, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from .reranker import CrossFeatureReranker
from .retrievers import BM25Retriever, DenseVectorRetriever, HybridRRFRetriever

__all__ = [
    "BM25Retriever",
    "CrossFeatureReranker",
    "DenseVectorRetriever",
    "DocumentChunk",
    "HybridRRFRetriever",
    "check_faithfulness",
    "chunk_document",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
