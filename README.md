---
title: Hybrid RAG Studio
emoji: 🔍
colorFrom: cyan
colorTo: slate
sdk: docker
app_port: 7860
---

# LangChain & Hugging Face RAG + AI Agents

A practical Python workspace showcasing end-to-end **Retrieval-Augmented Generation (RAG)** pipelines (FAISS & PostgreSQL `pgvector`), **Hybrid Search** (semantic vector + PostgreSQL full-text keyword search with Reciprocal Rank Fusion), **Cross-Encoder Reranking**, **Retrieval Evaluation** (`Precision@K`, `Recall@K`, `MRR`), and **LangChain / LangGraph Agents** powered by Gemini and Hugging Face Sentence Transformers.

## Tech Stack

- **Python**: 3.12+ (managed with [`uv`](https://docs.astral.sh/uv/))
- **LLMs & Agent Frameworks**: Google Gemini (`google-genai`), LangChain, LangGraph
- **Embeddings & Reranking**: `sentence-transformers` (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Vector Stores & Search**: `faiss-cpu`, PostgreSQL with `pgvector` (`psycopg`)
- **Interactive UI & PDF Parsing**: `streamlit`, `pypdf`

## Where to Start (Zero-Knowledge Guide)

Not sure where to begin? Pick the path that matches what you want to explore:

1. **No database setup needed — Interactive UI (Recommended first stop)**
   Run [`app.py`](src/langchain_huggingface/app.py) with Streamlit. You can upload any PDF/text/image (or click **Load Sample** to use the built-in policy docs), watch chunking, FAISS embeddings, BM25 keyword search, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and evaluation metrics (`Precision@K`, `Recall@K`, `MRR`, `MAP`) happen live.
2. **No database setup needed — Minimal CLI RAG**
   Read and run [`rag_faiss.py`](src/langchain_huggingface/rag/rag_faiss.py) (~200 lines) to see the core chunk → embed → FAISS → Gemini answer loop in plain Python.
3. **PostgreSQL + `pgvector` Production Pipeline (run in order)**
   1. `setup_pgvector.py` — creates the `document_chunks` table (`VECTOR(384)`).
   2. `ingest_pgvector.py` — reads `rag/Docs/*.txt`, chunks them, and stores embeddings in Postgres.
   3. `search_pgvector.py` — vector-only cosine similarity search.
   4. `rag_pgvector.py` — vector search + Gemini grounded answer.
   5. `hybrid_search.py` — combines vector search + Postgres full-text keyword search using RRF.
   6. `reranking.py` — adds Cross-Encoder second-stage reranking on top of hybrid search.
   7. `evaluate_retrieval.py` — benchmarks hybrid search vs Cross-Encoder reranking.
4. **Agents & Quick Examples**
   Explore [`examples/`](src/langchain_huggingface/examples) for bite-sized Gemini/RRF demos and [`agents/`](src/langchain_huggingface/agents) for tool-calling, memory, and supervisor multi-agent patterns.

## Project Structure

```text
.
├── Dockerfile                          # Hugging Face Spaces container build (port 7860)
├── .dockerignore
├── pyproject.toml
├── uv.lock
├── .env.example                        # Template for GOOGLE_API_KEY and DATABASE_URL
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Dark Obsidian Telemetry Streamlit theme
└── src/
    └── langchain_huggingface/
        ├── __init__.py
        ├── app.py                      # Interactive Streamlit UI for PDF/doc RAG & evaluation
        ├── rag/
        │   ├── Docs/                   # Sample HR/security policy docs for local & pgvector demos
        │   │   ├── leave_policy.txt
        │   │   └── remote_policy.txt
        │   ├── rag_faiss.py            # Local FAISS-based RAG pipeline (no DB required)
        │   ├── setup_pgvector.py       # Step 1: PostgreSQL & pgvector schema setup
        │   ├── ingest_pgvector.py      # Step 2: Document chunking & pgvector ingestion
        │   ├── search_pgvector.py      # Step 3: Vector similarity search with pgvector
        │   ├── rag_pgvector.py         # End-to-end RAG with pgvector + Gemini
        │   ├── hybrid_search.py        # Step 4: Vector + keyword search with RRF
        │   ├── reranking.py            # Step 5: Cross-Encoder reranking on hybrid results
        │   └── evaluate_retrieval.py   # Step 6: Precision@K, Recall@K, MRR, and MAP evaluation
        ├── agents/
        │   ├── memory_agent.py         # Stateless vs LangGraph InMemorySaver agent
        │   ├── multi_agent.py          # Supervisor + Research/Summary structured-output agents
        │   └── weather_agent.py        # Tool-calling weather agent (Open-Meteo API)
        └── examples/
            ├── gemini_quickstart.py            # Minimal Gemini API usage example
            └── reciprocal_rank_fusion_demo.py  # Standalone RRF scoring walkthrough
```

## Setup

1. **Install dependencies**

   ```bash
   uv sync
   ```

2. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Update `.env` with your `GOOGLE_API_KEY` and PostgreSQL `DATABASE_URL`.

## Running the Modules

### Interactive RAG UI (Streamlit)

Upload PDFs or text files, inspect chunking and FAISS vectors, trace hybrid retrieval + reranking step by step, and evaluate retrieval metrics:

```bash
uv run streamlit run src/langchain_huggingface/app.py
```

### RAG & Retrieval Pipeline

> **Note:** Scripts in `rag/` use relative imports/paths (such as `Docs/`), so `cd` into `src/langchain_huggingface/rag` first for the `pgvector` steps. `rag_faiss.py` works from anywhere.

```bash
cd src/langchain_huggingface/rag

# Local FAISS RAG
uv run rag_faiss.py

# PostgreSQL + pgvector pipeline
uv run setup_pgvector.py
uv run ingest_pgvector.py
uv run search_pgvector.py
uv run rag_pgvector.py

# Hybrid search, reranking, and evaluation
uv run hybrid_search.py
uv run reranking.py
uv run evaluate_retrieval.py
```

### Agents & Examples

```bash
# Agents
uv run src/langchain_huggingface/agents/weather_agent.py
uv run src/langchain_huggingface/agents/memory_agent.py
uv run src/langchain_huggingface/agents/multi_agent.py

# Examples
uv run src/langchain_huggingface/examples/gemini_quickstart.py
uv run src/langchain_huggingface/examples/reciprocal_rank_fusion_demo.py
```
