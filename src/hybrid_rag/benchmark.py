"""Reproducible 5-fold CV benchmark comparing Dense, BM25, Hybrid RRF, and Reranked retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.model_selection import KFold

from .chunker import DocumentChunk, chunk_document
from .metrics import check_faithfulness, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from .reranker import CrossFeatureReranker
from .retrievers import BM25Retriever, DenseVectorRetriever, HybridRRFRetriever


def build_technical_corpus() -> tuple[list[DocumentChunk], list[tuple[str, set[str]]]]:
    """Create a challenging multi-section technical corpus with confounders and 30 labeled queries."""
    raw_docs = [
        (
            "py_async",
            "Python Asyncio & Concurrency",
            "# Event Loop Scheduling\n"
            "The asyncio event loop multiplexes coroutines on a single OS thread via epoll or kqueue selectors. "
            "Synchronous blocking calls such as time.sleep stall the entire scheduler loop.\n"
            "# Task Cancellation & Cleanup\n"
            "Invoking task.cancel injects CancelledError at the next await point; cleanup handlers must avoid "
            "swallowing CancelledError silently inside broad except clauses.\n"
            "# Executor Offloading\n"
            "Blocking disk or CPU routines can be delegated with asyncio.to_thread without starving active coroutines.\n"
            "# Threading GIL Contention\n"
            "Standard Python threading shares one interpreter lock (GIL), limiting CPU parallelism compared with multiprocessing.",
        ),
        (
            "sql_index",
            "PostgreSQL Indexing Internals",
            "# B-Tree Composite Indexes\n"
            "A composite B-tree index on (tenant_id, created_at) accelerates range queries only when the leading column "
            "tenant_id is filtered in the predicate.\n"
            "# GIN Inverted Indexes\n"
            "PostgreSQL GIN indexes store inverted posting lists for JSONB documents, array containment, and tsvector search.\n"
            "# Partial Filtered Indexes\n"
            "Partial indexes with WHERE status = 'pending' shrink index size and speed up active job-queue scans.\n"
            "# BRIN Block Range Indexes\n"
            "BRIN indexes store min/max summaries per 128-page disk block for append-only time-series tables.",
        ),
        (
            "rag_eval",
            "RAG Retrieval & Groundedness",
            "# Precision@K and nDCG\n"
            "Precision@5 measures top-5 relevant chunk density, while nDCG@5 rewards placing exact matches at rank 1 "
            "via logarithmic position discounting.\n"
            "# Reciprocal Rank Fusion\n"
            "Reciprocal Rank Fusion combines heterogeneous BM25 and dense cosine rankings via 1 / (k + rank) "
            "without cross-engine score normalization.\n"
            "# Context Faithfulness\n"
            "Faithfulness verification checks whether every factual claim in a generated answer is supported by retrieved context "
            "passages to reduce unsupported hallucinations.\n"
            "# Sliding Window Chunking\n"
            "Overlapping sliding-window splits preserve sentence continuity across boundary transitions in long manuals.",
        ),
        (
            "dist_raft",
            "Distributed Consensus Protocols",
            "# Raft Leader Election\n"
            "Raft divides logical time into monotonically increasing terms; candidates win election only after gathering "
            "votes from a strict majority quorum.\n"
            "# Raft Log Commit Rule\n"
            "An entry is marked committed once replicated by the leader onto a majority of cluster followers.\n"
            "# Split Vote Mitigation\n"
            "Randomized election timeouts prevent repeated split votes when multiple nodes time out simultaneously.\n"
            "# Multi-Paxos Leases\n"
            "Multi-Paxos optimizes repeated consensus rounds by maintaining stable leader leases across sequential slots.",
        ),
        (
            "ml_eval",
            "LLM Evaluation & Reliability",
            "# Cohen Kappa Agreement\n"
            "Cohen's kappa adjusts observed inter-rater agreement for chance agreement on imbalanced pass/fail rubrics.\n"
            "# Process Supervision Checks\n"
            "Step-level symbolic verification detects flawed intermediate reasoning even when final answers match ground truth.\n"
            "# Prompt Regression Triage\n"
            "Regression diffing compares candidate prompt runs against pinned baselines across deterministic unit assertions.\n"
            "# Bradley-Terry Pairwise Scoring\n"
            "Pairwise win-rate matrices aggregate head-to-head model preferences while accounting for tie splits.",
        ),
        (
            "docker_net",
            "Docker & Container Hardening",
            "# Multi-Stage Dockerfiles\n"
            "Multi-stage builds separate compiler toolchains from minimal runtime images using COPY --from=builder.\n"
            "# Bridge DNS Discovery\n"
            "User-defined Docker bridge networks provide embedded DNS resolution across containers by service name.\n"
            "# Read-Only RootFS\n"
            "Launching containers with --read-only and cap-drop=ALL reduces post-exploitation filesystem tampering.\n"
            "# OverlayFS Layer Caching\n"
            "Ordering frequently changing COPY instructions late in a Dockerfile preserves immutable base layer cache hits.",
        ),
        (
            "fastapi_svc",
            "FastAPI Service Engineering",
            "# Pydantic HTTP 422 Validation\n"
            "FastAPI validates JSON request bodies against Pydantic schemas and emits structured HTTP 422 field errors.\n"
            "# Dependency Injection\n"
            "Depends() wires reusable database sessions, auth guards, and rate limiters into route handlers.\n"
            "# Lifespan Startup Hooks\n"
            "The async lifespan manager loads ML indexes and connection pools once before serving requests.\n"
            "# ASGI Middleware Ordering\n"
            "Starlette middleware wraps incoming ASGI scopes in reverse registration order around endpoint handlers.",
        ),
        (
            "graph_alg",
            "Graph Shortest Paths & Union-Find",
            "# Dijkstra Min-Heap\n"
            "Dijkstra finds single-source shortest paths in O((V + E) log V) time for non-negative edge weights.\n"
            "# Disjoint Set Union\n"
            "Union-Find with path compression and union by rank achieves amortized O(alpha(n)) connectivity queries.\n"
            "# Bellman-Ford Cycle Detection\n"
            "Bellman-Ford relaxes all edges V - 1 times and detects reachable negative cycles on the V-th pass.\n"
            "# Topological Kahn BFS\n"
            "Kahn's algorithm orders directed acyclic graphs iteratively by popping zero in-degree vertices from a queue.",
        ),
        (
            "stats_ab",
            "Statistical Hypothesis Testing",
            "# One-Way ANOVA F-Test\n"
            "One-way ANOVA tests whether three or more independent group means differ significantly.\n"
            "# Chi-Square Independence\n"
            "Pearson's chi-square contingency test evaluates statistical independence between categorical variables.\n"
            "# Welch Unequal-Variance T-Test\n"
            "Welch's t-test compares two sample means reliably when group variances and sample sizes differ.\n"
            "# Bonferroni Familywise Correction\n"
            "Bonferroni adjustment divides significance threshold alpha by m comparisons to cap false discoveries.",
        ),
        (
            "py_ast",
            "Python AST & Sandboxed Execution",
            "# AST Static Guardrails\n"
            "Traversing ast.Import and ast.Call rejects unsafe modules such as subprocess or eval prior to execution.\n"
            "# Isolated Mode Flag\n"
            "Running python -I strips user site-packages and script directory paths during isolated test execution.\n"
            "# Watchdog Timeouts\n"
            "Applying subprocess.run timeouts terminates runaway loops during automated grading.\n"
            "# Bytecode Compilation Checks\n"
            "Pre-compiling candidate AST trees via compile() catches syntax errors before launching worker processes.",
        ),
        (
            "sympy_math",
            "SymPy Symbolic Verification",
            "# Solution Set Equivalence\n"
            "Comparing solveset results over Reals flags dropped roots when a step divides by a variable expression.\n"
            "# Symbolic Derivative Verification\n"
            "SymPy sp.diff checks calculus differentiation transitions directly against symbolic ground truth.\n"
            "# Rational Probe Fallback\n"
            "Numerical evaluation at rational probe points catches mismatched radical expressions when simplify stalls.",
        ),
        (
            "cache_sys",
            "Distributed Caching Patterns",
            "# Cache-Aside Invalidation\n"
            "In cache-aside, services read Redis first, backfill on misses, and evict keys explicitly after writes.\n"
            "# Stampede Mitigation\n"
            "Request coalescing and jittered TTLs prevent synchronized cache expirations from overloading databases.\n"
            "# Consistent Hashing Rings\n"
            "Consistent hashing with virtual nodes bounds key movement to roughly 1/N during shard resizing.",
        ),
        # Confounder documents sharing domain vocabulary to stress dense compression & keyword matching
        (
            "err_codes",
            "Service Error & Status Codes",
            "# Error E_TIMEOUT_408\n"
            "Error code E_TIMEOUT_408 fires when an upstream worker exceeds the FastAPI gateway read deadline.\n"
            "# Error E_SCHEMA_422\n"
            "Error code E_SCHEMA_422 triggers when Pydantic model validation rejects an unexpected field type.\n"
            "# Error E_QUORUM_503\n"
            "Error code E_QUORUM_503 indicates a Raft follower cannot reach the current term leader for commit confirmation.\n"
            "# Error E_SANDBOX_403\n"
            "Error code E_SANDBOX_403 blocks candidate scripts that import forbidden modules detected during AST parsing.",
        ),
        (
            "sql_ops",
            "PostgreSQL Query Tuning & Locks",
            "# Index-Only Visibility Map\n"
            "PostgreSQL index-only scans avoid heap page reads when the visibility map marks tuples all-visible.\n"
            "# Hash Equality Indexes\n"
            "PostgreSQL hash indexes support single-column equality predicates but do not accelerate range scans.\n"
            "# Vacuum Autotune Bloat\n"
            "Autovacuum reclaims dead tuple storage in PostgreSQL tables and updates B-tree and GIN statistics.",
        ),
    ]

    chunks: list[DocumentChunk] = []
    for doc_id, title, body in raw_docs:
        chunks.extend(chunk_document(doc_id, title, body, chunk_size_words=70, overlap_words=15))

    queries: list[tuple[str, set[str]]] = [
        ("How should async cleanup blocks avoid hiding cancellation signals?", {"py_async_c1"}),
        ("Preventing coroutine loop stalls and offloading blocking calls", {"py_async_c0", "py_async_c2"}),
        ("Why Python threads struggle on CPU heavy loops vs multiprocessing", {"py_async_c3"}),
        ("Composite B-tree prefix column predicate requirement", {"sql_index_c0"}),
        ("Inverted posting lists for JSONB and text documents", {"sql_index_c1"}),
        ("Filtered queue index and block range min max summaries", {"sql_index_c2", "sql_index_c3"}),
        ("Top-5 retrieval density vs rank 1 logarithmic discounting", {"rag_eval_c0"}),
        ("Combining sparse and dense ranked lists without score calibration", {"rag_eval_c1"}),
        ("Verifying generated claims against retrieved evidence passages", {"rag_eval_c2"}),
        ("Preserving sentence continuity across manual splits", {"rag_eval_c3"}),
        ("Preventing repeated split votes in leader election", {"dist_raft_c2"}),
        ("Majority quorum election, commit rule, and stable leader leases", {"dist_raft_c0", "dist_raft_c1", "dist_raft_c3"}),
        ("Chance-corrected inter-annotator agreement on imbalanced rubrics", {"ml_eval_c0"}),
        ("Detecting intermediate reasoning errors behind correct final answers", {"ml_eval_c1"}),
        ("Pairwise win matrices and baseline prompt regression diffing", {"ml_eval_c2", "ml_eval_c3"}),
        ("Container filesystem immutability and dropped Linux capabilities", {"docker_net_c2"}),
        ("Dockerfile multi-stage artifact copying and layer cache ordering", {"docker_net_c0", "docker_net_c3"}),
        ("FastAPI JSON schema validation HTTP 422 responses", {"fastapi_svc_c0"}),
        ("Middleware wrapping order and startup lifespan resource loading", {"fastapi_svc_c2", "fastapi_svc_c3"}),
        ("Reusable dependency injection for database sessions and rate limits", {"fastapi_svc_c1"}),
        ("Connectivity queries in near-constant amortized time with path compression", {"graph_alg_c1"}),
        ("Relaxing edges to detect negative cycles vs non-negative min-heap", {"graph_alg_c0", "graph_alg_c2"}),
        ("Topological ordering of acyclic graphs via zero in-degree queue", {"graph_alg_c3"}),
        ("ANOVA group mean testing, Welch unequal variance, and Bonferroni cap", {"stats_ab_c0", "stats_ab_c2", "stats_ab_c3"}),
        ("Testing statistical independence of categorical counts", {"stats_ab_c1"}),
        ("AST import guardrails, isolated python -I mode, and timeouts", {"py_ast_c0", "py_ast_c1", "py_ast_c2"}),
        ("Pre-compiling candidate AST trees before worker spawn", {"py_ast_c3"}),
        ("Symbolic derivative checks and solveset dropped-root detection", {"sympy_math_c0", "sympy_math_c1"}),
        ("Database protection against synchronized cache TTL expirations", {"cache_sys_c1"}),
        ("Consistent hashing shard resizing and cache-aside eviction", {"cache_sys_c0", "cache_sys_c2"}),
    ]
    return chunks, queries


def _eval_rankings(rankings: list[list[str]], golds: list[set[str]], k: int = 5) -> dict[str, float]:
    n = len(rankings)
    return {
        "precision@1": round(sum(precision_at_k(r, g, 1) for r, g in zip(rankings, golds)) / n, 4),
        f"precision@{k}": round(sum(precision_at_k(r, g, k) for r, g in zip(rankings, golds)) / n, 4),
        f"recall@{k}": round(sum(recall_at_k(r, g, k) for r, g in zip(rankings, golds)) / n, 4),
        f"mrr@{k}": round(sum(mrr_at_k(r, g, k) for r, g in zip(rankings, golds)) / n, 4),
        f"ndcg@{k}": round(sum(ndcg_at_k(r, g, k) for r, g in zip(rankings, golds)) / n, 4),
    }


def run_benchmark() -> dict[str, Any]:
    """Run 5-fold cross-validated retrieval and reranking benchmark."""
    chunks, queries = build_technical_corpus()
    dense = DenseVectorRetriever(chunks, n_components=8)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRRFRetriever(chunks, dense_components=8, rrf_k=25)

    golds = [g for _, g in queries]
    dense_ranks = [[h.chunk.chunk_id for h in dense.retrieve(q, top_k=5)] for q, _ in queries]
    bm25_ranks = [[h.chunk.chunk_id for h in bm25.retrieve(q, top_k=5)] for q, _ in queries]
    hybrid_ranks = [[h.chunk.chunk_id for h in hybrid.retrieve(q, top_k=5)] for q, _ in queries]

    reranked_ranks: list[list[str]] = [[] for _ in queries]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in kf.split(queries):
        train_q = [queries[i] for i in train_idx]
        reranker = CrossFeatureReranker().fit(hybrid, train_q, candidate_pool=15)
        for i in test_idx:
            q_text, _ = queries[i]
            cands = hybrid.retrieve(q_text, top_k=15, candidate_pool=15)
            reranked = reranker.rerank(hybrid, q_text, cands, top_k=5)
            reranked_ranks[i] = [h.chunk.chunk_id for h in reranked]

    dense_m = _eval_rankings(dense_ranks, golds, k=5)
    bm25_m = _eval_rankings(bm25_ranks, golds, k=5)
    hybrid_m = _eval_rankings(hybrid_ranks, golds, k=5)
    rerank_m = _eval_rankings(reranked_ranks, golds, k=5)

    top_chunks = hybrid.retrieve(queries[7][0], top_k=3)
    grounded_ans = "Reciprocal Rank Fusion combines BM25 and dense cosine rankings using 1 / (k + rank) without score normalization."
    hallucinated_ans = "Reciprocal Rank Fusion requires training a 12-layer neural transformer on GPU clusters."
    faith_grounded = check_faithfulness(grounded_ans, [h.chunk for h in top_chunks])
    faith_halluc = check_faithfulness(hallucinated_ans, [h.chunk for h in top_chunks])

    rel_p1_gain = (
        (rerank_m["precision@1"] - dense_m["precision@1"]) / dense_m["precision@1"]
        if dense_m["precision@1"] > 0
        else 0.0
    )
    rel_mrr_gain = (
        (rerank_m["mrr@5"] - dense_m["mrr@5"]) / dense_m["mrr@5"]
        if dense_m["mrr@5"] > 0
        else 0.0
    )

    return {
        "corpus_chunks": len(chunks),
        "query_count": len(queries),
        "dense_only": dense_m,
        "bm25_only": bm25_m,
        "hybrid_rrf": hybrid_m,
        "hybrid_rrf_reranked_5fold_cv": rerank_m,
        "relative_precision_at_1_gain_vs_dense": round(rel_p1_gain, 4),
        "relative_mrr_at_5_gain_vs_dense": round(rel_mrr_gain, 4),
        "faithfulness_demo": {
            "grounded_score": faith_grounded["faithfulness_score"],
            "hallucinated_score": faith_halluc["faithfulness_score"],
        },
    }


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
    out_path = Path(__file__).resolve().parents[2] / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
