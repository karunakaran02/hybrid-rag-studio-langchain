
"""Step 1 (pgvector pipeline): Create the document_chunks table in PostgreSQL.

Requires DATABASE_URL in .env pointing to a Postgres database with the pgvector extension enabled.
Run from src/langchain_huggingface/rag/: uv run setup_pgvector.py
"""

import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv(override=True)

DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection():
    """Open a PostgreSQL connection with pgvector type support registered."""
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from .env")

    connection = psycopg.connect(DATABASE_URL)

    # Register pgvector support with psycopg
    register_vector(connection)

    return connection


def create_table():
    """Create the document_chunks table if it does not already exist."""
    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding VECTOR(384) NOT NULL
                );
            """)

        connection.commit()

    print("Document chunks table created successfully!")


if __name__ == "__main__":
    create_table()
