
"""Step 5 (pgvector pipeline): Rerank hybrid search candidates using a Hugging Face Cross-Encoder.

Run from src/langchain_huggingface/rag/: uv run reranking.py
"""

from sentence_transformers import CrossEncoder

try:
    from .hybrid_search import hybrid_search
except ImportError:
    from hybrid_search import hybrid_search


# Load Cross-Encoder model
print("Loading Cross-Encoder model...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_documents(query, top_k=3, candidate_k=10):
    """Retrieve hybrid candidates and reorder them using a Cross-Encoder relevance model."""
    # Step 1: Retrieve candidate chunks
    candidates = hybrid_search(
        query,
        top_k=candidate_k
    )

    if not candidates:
        return []

    # Step 2: Prepare question-document pairs
    pairs = [
        (query, document["content"])
        for document in candidates
    ]

    # Step 3: Calculate relevance scores
    scores = reranker.predict(pairs)

    # Step 4: Attach scores
    reranked_results = []

    for document, score in zip(candidates, scores):
        result = document.copy()
        result["rerank_score"] = float(score)
        reranked_results.append(result)

    # Step 5: Sort by Cross-Encoder score
    reranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Step 6: Return top results
    return reranked_results[:top_k]


if __name__ == "__main__":

    query = input("\nEnter your question: ")

    results = rerank_documents(
        query,
        top_k=3,
        candidate_k=10
    )

    print("\n----- CROSS-ENCODER RERANKING RESULTS -----")

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("ID:", result["id"])
        print("Source:", result["source"])
        print("RRF Score:", result.get("rrf_score"))
        print("Rerank Score:", result["rerank_score"])
        print("Content:", result["content"])
