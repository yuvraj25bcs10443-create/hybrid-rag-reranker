# Hybrid RAG & Cross-Feature Reranking Engine

![CI](https://github.com/yuvraj25bcs10443-create/hybrid-rag-reranker/actions/workflows/ci.yml/badge.svg)

Hybrid retrieval engine combining sparse `BM25Okapi`, L2-normalized dense embeddings (`TF-IDF + TruncatedSVD`), Reciprocal Rank Fusion (RRF), a 5-fold cross-validated `LogisticRegression` cross-feature reranker, and sentence-level context faithfulness checks.

## Verified Benchmark (`53` Chunks, `30` Queries, 5-Fold CV)
| Pipeline Stage | Precision@1 | Recall@5 | MRR@5 | nDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| Dense-Only (`SVD`) | `0.8000` | `0.9667` | `0.8650` | `0.8839` |
| Hybrid `RRF` | `0.9000` | `1.0000` | `0.9417` | `0.9537` |
| **Hybrid `RRF` + Reranker (5-Fold CV)** | **`1.0000`** (`+25.0%`) | **`1.0000`** | **`1.0000`** (`+15.61%`) | **`1.0000`** |

- **Faithfulness Check:** `1.0` score on grounded responses vs. `0.0` on hallucinated claims.

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
PYTHONPATH=src python -m hybrid_rag.benchmark
```
