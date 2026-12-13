"""Unit and cross-validated benchmark tests for Hybrid RAG & Reranker."""

from hybrid_rag.benchmark import build_technical_corpus, run_benchmark
from hybrid_rag.chunker import chunk_document
from hybrid_rag.metrics import check_faithfulness, mrr_at_k, ndcg_at_k, precision_at_k
from hybrid_rag.retrievers import HybridRRFRetriever


def test_heading_aware_chunking_splits_with_overlap():
    text = "# Intro\n" + " ".join(f"w{i}" for i in range(120))
    chunks = chunk_document("doc1", "Guide", text, chunk_size_words=50, overlap_words=10)
    assert len(chunks) == 3
    assert chunks[0].title == "Guide :: Intro"
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_retrieval_and_faithfulness_metrics():
    assert precision_at_k(["a", "b", "c", "d", "e"], {"b", "e"}, k=5) == 0.4
    assert mrr_at_k(["x", "b", "c"], {"b"}, k=5) == 0.5
    assert ndcg_at_k(["b", "x"], {"b"}, k=5) == 1.0

    chunks, _ = build_technical_corpus()
    hybrid = HybridRRFRetriever(chunks)
    hits = hybrid.retrieve("Cohen's kappa imbalanced rubrics", top_k=3)
    res = check_faithfulness(
        "Cohen's kappa corrects observed agreement for chance overlap on imbalanced rubrics.",
        [h.chunk for h in hits],
    )
    assert res["faithfulness_score"] == 1.0


def test_hybrid_reranker_outperforms_dense_baseline():
    metrics = run_benchmark()
    assert metrics["corpus_chunks"] == 53
    assert metrics["query_count"] == 30
    assert metrics["hybrid_rrf_reranked_5fold_cv"]["mrr@5"] > metrics["dense_only"]["mrr@5"]
    assert metrics["faithfulness_demo"]["grounded_score"] > metrics["faithfulness_demo"]["hallucinated_score"]
