"""Standalone local FAISS RAG pipeline (no PostgreSQL required).

Loads sample .txt policy files from Docs/, chunks them, indexes embeddings in FAISS,
retrieves relevant context, and answers questions with Gemini.
"""

from pathlib import Path
import re

import faiss
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path(__file__).parent / "Docs"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 500
TOP_K = 2
SIMILARITY_THRESHOLD = 0.2

SPLIT_LEVELS = (
    (re.compile(r"\n\s*\n|(?=^\s*(?:\d+(?:[.)])?\s+[A-Z]|[•*-]\s+))", re.MULTILINE), "\n\n"),
    (re.compile(r"(?<=[.!?])\s+"), " "),
    (re.compile(r"\s+"), " "),
)


def load_documents(docs_dir: Path) -> list[dict]:
    """Load all .txt files from docs_dir as document dictionaries."""
    return [
        {"text": file_path.read_text(encoding="utf-8"), "source": file_path.name}
        for file_path in sorted(docs_dir.glob("*.txt"))
    ]


def split_text(text: str, chunk_size: int = CHUNK_SIZE, level: int = 0) -> list[str]:
    """Split text into chunks within chunk_size, preserving sections and sentences."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    cleaned = text.strip()
    if not cleaned or len(cleaned) <= chunk_size or level >= len(SPLIT_LEVELS):
        return [cleaned] if cleaned else []

    pattern, joiner = SPLIT_LEVELS[level]
    parts = [part.strip() for part in pattern.split(cleaned) if part.strip()]

    chunks: list[str] = []
    current = ""

    for part in parts:
        if len(part) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_text(part, chunk_size, level + 1))
            continue

        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part

    if current:
        chunks.append(current)

    return chunks


def create_chunks(documents: list[dict], chunk_size: int = CHUNK_SIZE) -> list[dict]:
    """Split documents into chunks while preserving source metadata."""
    chunks: list[dict] = []
    for document in documents:
        for chunk_id, text in enumerate(split_text(document["text"], chunk_size)):
            chunks.append({
                "text": text,
                "source": document["source"],
                "chunk_id": chunk_id,
            })
    return chunks


def build_index(chunks: list[dict], model: SentenceTransformer) -> faiss.IndexFlatIP:
    """Embed chunk texts and store them in a FAISS inner-product index."""
    if not chunks:
        raise ValueError("No chunks available to index")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True).astype("float32")
    print("\nChunk embeddings shape:", embeddings.shape)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    print("Total vectors stored in FAISS:", index.ntotal)
    return index


def retrieve_chunks(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list[dict],
    model: SentenceTransformer,
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[list[dict], list[float]]:
    """Find the most relevant chunks for a query above the similarity threshold."""
    query_embedding = model.encode([query], normalize_embeddings=True).astype("float32")
    distances, indices = index.search(query_embedding, min(top_k, index.ntotal))

    retrieved: list[dict] = []
    print("\nRetrieval results:")

    for score, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue

        chunk = chunks[idx]
        accepted = score >= threshold
        status = "ACCEPTED" if accepted else "REJECTED"

        print(
            f"\nChunk index: {idx} | Score: {score:.4f} | "
            f"Source: {chunk['source']} | Chunk ID: {chunk['chunk_id']} | {status}"
        )

        if accepted:
            retrieved.append(chunk)

    return retrieved, distances[0].tolist()


def generate_answer(query: str, retrieved_chunks: list[dict], client: genai.Client) -> str:
    """Ask Gemini to answer the query using only the retrieved chunks."""
    if not retrieved_chunks:
        return "I don't have information about that in the provided documents."

    context = "\n\n".join(
        f"Source: {chunk['source']}\n\n{chunk['text']}"
        for chunk in retrieved_chunks
    )

    instructions = (
        "Answer the user's question using only the provided context.\n"
        "If the answer cannot be found in the context, "
        "say that the information is not available.\n"
        "Do not invent information."
    )
    prompt = f"{instructions}\n\nContext:\n{context}\n\nQuestion:\n{query}\n\nAnswer:"

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text or ""


def rag_answer(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list[dict],
    model: SentenceTransformer,
    client: genai.Client,
    top_k: int = TOP_K,
) -> tuple[str, list[dict], list[float]]:
    """Run retrieval and answer generation for a user query."""
    retrieved_chunks, scores = retrieve_chunks(query, index, chunks, model, top_k=top_k)
    answer = generate_answer(query, retrieved_chunks, client)
    return answer, retrieved_chunks, scores


def main() -> None:
    """Load sample docs, build an in-memory FAISS index, and run a sample RAG query."""
    load_dotenv()
    client = genai.Client()

    documents = load_documents(DOCS_DIR)
    print("Total original documents:", len(documents))
    for doc in documents:
        print(f"Source: {doc['source']} | Characters: {len(doc['text'])}")

    chunks = create_chunks(documents)
    print("\nTotal generated chunks:", len(chunks))
    for i, chunk in enumerate(chunks):
        print(f"\n----- CHUNK {i} -----")
        print("Source:", chunk["source"])
        print("Chunk ID:", chunk["chunk_id"])
        print("Text:", chunk["text"])
        print("Character count:", len(chunk["text"]))

    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    index = build_index(chunks, embedding_model)

    question = "Any instruction about VPN"
    answer, retrieved_chunks, scores = rag_answer(
        question, index, chunks, embedding_model, client
    )

    print("\nQuestion:", question)
    print("\nRetrieved chunks:")
    for i, chunk in enumerate(retrieved_chunks, start=1):
        print(f"\n----- RETRIEVED CHUNK {i} -----")
        print("Source:", chunk["source"])
        print("Chunk ID:", chunk["chunk_id"])
        print("Text:", chunk["text"])

    print("\nSimilarity scores:", scores)
    print("\nAnswer:\n" + answer)


if __name__ == "__main__":
    main()
