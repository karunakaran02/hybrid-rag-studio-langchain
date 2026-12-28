
"""Minimal standalone demonstration of Reciprocal Rank Fusion (RRF).

Shows how vector rankings and keyword rankings are combined without needing a database.
"""


def reciprocal_rank_fusion(
    vector_results,
    keyword_results,
    k=60
):
    """Combine vector and keyword ranked chunk IDs into a single sorted list."""
    scores = {}

    # Process vector search rankings
    for rank, chunk_id in enumerate(vector_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0) + (
            1 / (k + rank)
        )

    # Process keyword search rankings
    for rank, chunk_id in enumerate(keyword_results, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0) + (
            1 / (k + rank)
        )

    # Sort chunks by combined RRF score
    ranked_results = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results


def main() -> None:
    """Run a small standalone RRF demonstration."""
    vector_results = [8, 10, 12]
    keyword_results = [10, 8, 15]

    results = reciprocal_rank_fusion(
        vector_results,
        keyword_results
    )

    print("RRF Results:")

    for chunk_id, score in results:
        print(f"Chunk ID: {chunk_id}, RRF Score: {score:.6f}")


if __name__ == "__main__":
    main()
