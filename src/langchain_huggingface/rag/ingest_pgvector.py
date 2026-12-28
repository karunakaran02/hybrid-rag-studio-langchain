
"""Step 2 (pgvector pipeline): Chunk .txt files from Docs/, embed them, and insert into PostgreSQL.

Run setup_pgvector.py first, then run from src/langchain_huggingface/rag/: uv run ingest_pgvector.py
"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Load the existing embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def split_text(text, chunk_size=500, chunk_overlap=100):
    """
    Split text into overlapping chunks.
    """

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - chunk_overlap

    return chunks


def ingest_documents():
    """Read .txt files from Docs/, split into chunks, embed, and store in PostgreSQL."""
    docs_path = Path(__file__).parent / "Docs"

    if not docs_path.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {docs_path.resolve()}"
        )

    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from .env")

    total_chunks = 0

    with psycopg.connect(DATABASE_URL) as connection:

        register_vector(connection)

        with connection.cursor() as cursor:

            for file_path in docs_path.glob("*.txt"):

                print(f"\nProcessing: {file_path.name}")

                text = file_path.read_text(encoding="utf-8")

                chunks = split_text(text)

                print(f"Generated chunks: {len(chunks)}")

                # Convert chunks into embeddings
                embeddings = model.encode(
                    chunks,
                    normalize_embeddings=True
                )

                # Store text and embeddings in PostgreSQL
                for chunk, embedding in zip(chunks, embeddings):

                    cursor.execute(
                        """
                        INSERT INTO document_chunks
                        (source, content, embedding)
                        VALUES (%s, %s, %s)
                        """,
                        (
                            file_path.name,
                            chunk,
                            embedding.tolist()
                        )
                    )

                total_chunks += len(chunks)

        connection.commit()

    print(f"\nTotal chunks inserted: {total_chunks}")


if __name__ == "__main__":
    ingest_documents()
