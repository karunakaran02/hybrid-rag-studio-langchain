
"""Step 6 (pgvector pipeline): Evaluate Hybrid Search vs Cross-Encoder Reranking.

Computes Precision@K, Recall@K, MRR, and MAP over a small labeled test suite.
Run from src/langchain_huggingface/rag/: uv run evaluate_retrieval.py
"""

try:
    from .hybrid_search import hybrid_search
    from .reranking import rerank_documents
except ImportError:
    from hybrid_search import hybrid_search
    from reranking import rerank_documents


# Test questions and manually verified relevant chunk IDs
test_cases = [
    {
        "question": "What are the VPN and MFA requirements?",
        "relevant_ids": {8, 12}
    },
    {
        "question": "How many annual leave days are available?",
        "relevant_ids": {1, 4}
    },
    {
        "question": "What is the company laptop security policy?",
        "relevant_ids": {8, 10}
    }
]


# Precision@K
def precision_at_k(retrieved_ids, relevant_ids, k):
    """Fraction of the top-k retrieved chunks that are relevant."""
    retrieved_top_k = retrieved_ids[:k]

    if not retrieved_top_k:
        return 0.0

    relevant_retrieved = sum(
        1 for chunk_id in retrieved_top_k
        if chunk_id in relevant_ids
    )

    return relevant_retrieved / len(retrieved_top_k)


# Recall@K
def recall_at_k(retrieved_ids, relevant_ids, k):
    """Fraction of all relevant chunks found inside the top-k results."""
    if not relevant_ids:
        return 0.0

    retrieved_top_k = retrieved_ids[:k]

    relevant_retrieved = sum(
        1 for chunk_id in retrieved_top_k
        if chunk_id in relevant_ids
    )

    return relevant_retrieved / len(relevant_ids)


# Reciprocal Rank (RR)
def reciprocal_rank(retrieved_ids, relevant_ids):
    """Reciprocal of the rank of the first relevant chunk (0.0 if none found)."""
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# Mean Reciprocal Rank (MRR)
def mean_reciprocal_rank(rr_scores):
    """Average Reciprocal Rank across all evaluated queries."""
    if not rr_scores:
        return 0.0

    return sum(rr_scores) / len(rr_scores)


# Average Precision (AP)
def average_precision(retrieved_ids, relevant_ids):
    """Average Precision across all relevant hits for a single query."""
    if not relevant_ids:
        return 0.0

    relevant_count = 0
    precision_sum = 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            relevant_count += 1

            precision = relevant_count / rank
            precision_sum += precision

    return precision_sum / len(relevant_ids)


# Mean Average Precision (MAP)
def mean_average_precision(ap_scores):
    """Average of Average Precision scores across all evaluated queries."""
    if not ap_scores:
        return 0.0

    return sum(ap_scores) / len(ap_scores)


def main() -> None:
    """Run the retrieval evaluation suite for Hybrid Search and Cross-Encoder Reranking."""
    # Evaluation configuration
    k = 3
    candidate_k = 10

    hybrid_precision_scores = []
    hybrid_recall_scores = []
    hybrid_rr_scores = []
    hybrid_ap_scores = []

    rerank_precision_scores = []
    rerank_recall_scores = []
    rerank_rr_scores = []
    rerank_ap_scores = []

    # Run evaluation
    for test in test_cases:
        question = test["question"]
        relevant_ids = test["relevant_ids"]

        print("\n" + "=" * 60)
        print("Question:", question)
        print("Relevant IDs:", relevant_ids)

        # 1. Hybrid Search
        hybrid_results = hybrid_search(
            question,
            top_k=k
        )

        hybrid_ids = [
            row["id"] for row in hybrid_results
        ]

        hybrid_precision = precision_at_k(
            hybrid_ids, relevant_ids, k
        )

        hybrid_recall = recall_at_k(
            hybrid_ids, relevant_ids, k
        )

        hybrid_rr = reciprocal_rank(
            hybrid_ids, relevant_ids
        )

        hybrid_ap = average_precision(
            hybrid_ids, relevant_ids
        )

        hybrid_precision_scores.append(hybrid_precision)
        hybrid_recall_scores.append(hybrid_recall)
        hybrid_rr_scores.append(hybrid_rr)
        hybrid_ap_scores.append(hybrid_ap)

        print("\n--- HYBRID SEARCH ---")
        print("Retrieved IDs:", hybrid_ids)
        print(f"Precision@{k}: {hybrid_precision:.3f}")
        print(f"Recall@{k}: {hybrid_recall:.3f}")
        print(f"Reciprocal Rank: {hybrid_rr:.3f}")
        print(f"Average Precision (AP): {hybrid_ap:.3f}")

        # 2. Cross-Encoder Reranking
        rerank_results = rerank_documents(
            question,
            top_k=k,
            candidate_k=candidate_k
        )

        rerank_ids = [
            row["id"] for row in rerank_results
        ]

        rerank_precision = precision_at_k(
            rerank_ids, relevant_ids, k
        )

        rerank_recall = recall_at_k(
            rerank_ids, relevant_ids, k
        )

        rerank_rr = reciprocal_rank(
            rerank_ids, relevant_ids
        )

        rerank_ap = average_precision(
            rerank_ids, relevant_ids
        )

        rerank_precision_scores.append(rerank_precision)
        rerank_recall_scores.append(rerank_recall)
        rerank_rr_scores.append(rerank_rr)
        rerank_ap_scores.append(rerank_ap)

        print("\n--- CROSS-ENCODER RERANKING ---")
        print("Retrieved IDs:", rerank_ids)
        print(f"Precision@{k}: {rerank_precision:.3f}")
        print(f"Recall@{k}: {rerank_recall:.3f}")
        print(f"Reciprocal Rank: {rerank_rr:.3f}")
        print(f"Average Precision (AP): {rerank_ap:.3f}")

    # Final evaluation summary
    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")

    print("\nHYBRID SEARCH")

    print(
        f"Average Precision@{k}: "
        f"{sum(hybrid_precision_scores) / len(hybrid_precision_scores):.3f}"
    )

    print(
        f"Average Recall@{k}: "
        f"{sum(hybrid_recall_scores) / len(hybrid_recall_scores):.3f}"
    )

    print(
        f"Mean Reciprocal Rank (MRR): "
        f"{mean_reciprocal_rank(hybrid_rr_scores):.3f}"
    )

    print(
        f"Mean Average Precision (MAP): "
        f"{mean_average_precision(hybrid_ap_scores):.3f}"
    )

    print("\nCROSS-ENCODER RERANKING")

    print(
        f"Average Precision@{k}: "
        f"{sum(rerank_precision_scores) / len(rerank_precision_scores):.3f}"
    )

    print(
        f"Average Recall@{k}: "
        f"{sum(rerank_recall_scores) / len(rerank_recall_scores):.3f}"
    )

    print(
        f"Mean Reciprocal Rank (MRR): "
        f"{mean_reciprocal_rank(rerank_rr_scores):.3f}"
    )

    print(
        f"Mean Average Precision (MAP): "
        f"{mean_average_precision(rerank_ap_scores):.3f}"
    )


if __name__ == "__main__":
    main()
