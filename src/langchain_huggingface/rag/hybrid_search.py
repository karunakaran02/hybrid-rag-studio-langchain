
"""Hybrid retrieval combining pgvector cosine similarity and PostgreSQL full-text search via RRF."""

import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Same embedding model used during ingestion
model = SentenceTransformer("all-MiniLM-L6-v2")


def reciprocal_rank_fusion(vector_results, keyword_results, k=60):
    """Merge ranked vector and keyword results using Reciprocal Rank Fusion (RRF)."""
    fused = {}

    def get_entry(chunk_id, source, content):
        if chunk_id not in fused:
            fused[chunk_id] = {
                "id": chunk_id,
                "source": source,
                "content": content,
                "rrf_score": 0.0,
                "vector_rank": None,
                "keyword_rank": None,
                "similarity": None,
                "keyword_score": None,
            }
        return fused[chunk_id]

    for rank, (chunk_id, source, content, similarity) in enumerate(vector_results, start=1):
        entry = get_entry(chunk_id, source, content)
        entry["rrf_score"] += 1 / (k + rank)
        entry["vector_rank"] = rank
        entry["similarity"] = float(similarity)

    for rank, (chunk_id, source, content, keyword_score) in enumerate(keyword_results, start=1):
        entry = get_entry(chunk_id, source, content)
        entry["rrf_score"] += 1 / (k + rank)
        entry["keyword_rank"] = rank
        entry["keyword_score"] = float(keyword_score)

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


def hybrid_search(query, top_k=3, candidate_k=10):
    """Run vector search and keyword search against pgvector, then fuse rankings with RRF."""
    # 1. Generate query embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from .env")

    with psycopg.connect(DATABASE_URL) as connection:

        register_vector(connection)

        with connection.cursor() as cursor:

            # 2. Vector search
            cursor.execute(
                """
                WITH unique_chunks AS (
                    SELECT DISTINCT ON (source, content)
                        id,
                        source,
                        content,
                        embedding
                    FROM document_chunks
                    ORDER BY
                        source,
                        content,
                        embedding <=> %s,
                        id
                )
                SELECT
                    id,
                    source,
                    content,
                    1 - (embedding <=> %s) AS similarity
                FROM unique_chunks
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (
                    query_embedding,
                    query_embedding,
                    query_embedding,
                    candidate_k
                )
            )

            vector_results = cursor.fetchall()

            # 3. Keyword search
            cursor.execute(
                """
                WITH keyword_query AS (
                    SELECT replace(
                        plainto_tsquery('english', %s)::text,
                        ' & ',
                        ' | '
                    )::tsquery AS q
                ),
                unique_chunks AS (
                    SELECT DISTINCT ON (source, content)
                        id,
                        source,
                        content,
                        ts_rank(
                            to_tsvector('english', content),
                            keyword_query.q
                        ) AS keyword_score
                    FROM document_chunks
                    CROSS JOIN keyword_query
                    WHERE
                        to_tsvector('english', content)
                        @@ keyword_query.q
                    ORDER BY
                        source,
                        content,
                        keyword_score DESC,
                        id
                )
                SELECT
                    id,
                    source,
                    content,
                    keyword_score
                FROM unique_chunks
                ORDER BY keyword_score DESC
                LIMIT %s
                """,
                (
                    query,
                    candidate_k
                )
            )

            keyword_results = cursor.fetchall()

    # Connection closes only after both searches finish.

    # 4. Combine both rankings using RRF
    fused_results = reciprocal_rank_fusion(
        vector_results,
        keyword_results
    )

    # 5. Return top results
    return fused_results[:top_k]


if __name__ == "__main__":

    user_query = input("\nEnter your question: ")

    results = hybrid_search(
        user_query,
        top_k=3,
        candidate_k=10
    )

    print("\n----- HYBRID SEARCH RESULTS -----")

    if not results:
        print("No relevant documents found.")

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print(f"ID: {result['id']}")
        print(f"Source: {result['source']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Vector Rank: {result['vector_rank']}")
        print(f"Keyword Rank: {result['keyword_rank']}")
        print(f"Similarity: {result['similarity']}")
        print(f"Keyword Score: {result['keyword_score']}")
        print(f"Content: {result['content']}")
