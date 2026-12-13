# Hybrid RAG & Cross-Feature Reranking Engine

Hybrid retrieval engine combining sparse `BM25Okapi`, L2-normalized dense embeddings (`TF-IDF + TruncatedSVD`), Reciprocal Rank Fusion (RRF), a 5-fold cross-validated `LogisticRegression` cross-feature reranker, and sentence-level context faithfulness checks.

## Features
- **Heading-Aware Chunking:** Preserves Markdown section headers and configurable token-window overlaps.
- **Hybrid RRF Retrieval:** Fuses sparse lexical (`BM25Okapi`) and dense cosine rankings without cross-engine score calibration.
- **Cross-Feature Reranking:** Scores query-chunk pairs using normalized BM25, dense cosine, RRF rank, title coverage, bigram overlap, exact phrase hit, and match span density.
- **Evaluation & Faithfulness Suite:** Computes `Precision@5`, `Recall@5`, `MRR@5`, `nDCG@5`, and sentence-level groundedness against retrieved passages.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m hybrid_rag.benchmark
```
