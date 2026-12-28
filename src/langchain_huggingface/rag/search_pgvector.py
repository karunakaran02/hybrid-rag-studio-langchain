
"""Step 3 (pgvector pipeline): Run cosine similarity vector search against PostgreSQL pgvector.

Requires ingested chunks in document_chunks (run ingest_pgvector.py first).
"""

import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Load the same embedding model used during ingestion
model = SentenceTransformer("all-MiniLM-L6-v2")


def search_documents(query, top_k=3):
    """Embed the query and return the top_k most similar chunks from PostgreSQL."""
    # 1. Convert user question into an embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from .env")

    # 2. Connect to PostgreSQL
    with psycopg.connect(DATABASE_URL) as connection:

        # Register pgvector support
        register_vector(connection)

        with connection.cursor() as cursor:

            # 3. Perform cosine similarity search
            cursor.execute(
                """
                SELECT
                    source,
                    content,
                    1 - (embedding <=> %s) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (
                    query_embedding,
                    query_embedding,
                    top_k
                )
            )

            results = cursor.fetchall()

    return results


if __name__ == "__main__":

    user_query = input("\nEnter your question: ")

    results = search_documents(user_query, top_k=3)

    print("\n----- RETRIEVED DOCUMENT CHUNKS -----")

    if not results:
        print("No documents found.")

    for index, (source, content, similarity) in enumerate(results, start=1):

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Similarity: {similarity:.4f}")
        print(f"Content: {content}")
