"""Interactive Streamlit studio for inspecting every stage of a Hybrid RAG pipeline.

Pipeline stages covered in this app:
1. Extract text from uploaded PDF/text/image files (with Gemini Vision OCR fallback).
2. Split documents into overlapping chunks and store L2-normalized vectors in FAISS.
3. Run Hybrid Search combining semantic vectors (FAISS) and BM25 keyword scores via RRF.
4. Rerank candidates with a Cross-Encoder model and generate grounded answers with Gemini.
5. Inspect chunks, 2D PCA embeddings, cosine heatmaps, and Precision/Recall/MRR/MAP metrics.
"""

from io import BytesIO
from pathlib import Path
import hashlib
import html
import math
import re
import time

import altair as alt
import faiss
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration & Cached Models
# ---------------------------------------------------------------------------

load_dotenv()

SAMPLE_DOCS_DIR = Path(__file__).parent / "rag" / "Docs"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "the", "this", "to", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your",
}

SUPPORTED_EXTENSIONS = ["pdf", "txt", "md", "csv", "json", "png", "jpg", "jpeg", "webp"]
IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

DEFAULT_SIDEBAR_CONFIG = {
    "cfg_chunk_size": 500,
    "cfg_chunk_overlap": 50,
    "cfg_candidate_k": 8,
    "cfg_top_k": 3,
    "cfg_rrf_k": 60,
    "cfg_similarity_threshold": 0.1,
    "cfg_use_reranker": True,
}


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the dense SentenceTransformer embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner="Loading Cross-Encoder reranker...")
def get_reranker_model() -> CrossEncoder:
    """Load and cache the Cross-Encoder model used for second-stage reranking."""
    return CrossEncoder(RERANKER_MODEL_NAME)


# ---------------------------------------------------------------------------
# Document Extraction & OCR
# ---------------------------------------------------------------------------


def parse_ocr_pages(file_name: str, ocr_text: str) -> list[dict]:
    """Split Gemini OCR response into per-page document dictionaries."""
    cleaned = ocr_text.strip()
    if not cleaned:
        return []

    parts = re.split(r"===\s*PAGE\s+(\d+)\s*===", cleaned, flags=re.IGNORECASE)
    if len(parts) >= 3:
        pages = []
        for idx in range(1, len(parts), 2):
            page_num = int(parts[idx])
            page_text = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
            if page_text:
                pages.append({"source": file_name, "page": page_num, "text": page_text})
        if pages:
            return pages

    return [{"source": file_name, "page": 1, "text": cleaned}]


def extract_with_gemini_ocr(
    file_name: str,
    raw_bytes: bytes,
    mime_type: str,
) -> tuple[list[dict], str | None]:
    """Use Gemini multimodal vision to OCR scanned PDFs or images."""
    try:
        client = genai.Client()
        doc_part = types.Part.from_bytes(data=raw_bytes, mime_type=mime_type)
        prompt = (
            "Extract all readable text, headings, tables, values, units, and notes from every page. "
            "Start each page with '=== PAGE N ===' (where N is the 1-based page number). "
            "Format table rows cleanly on separate lines. Do not summarize or omit any values."
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[doc_part, prompt],
        )
        return parse_ocr_pages(file_name, response.text or ""), None
    except Exception as exc:
        return [], str(exc)


def extract_document_pages(
    file_name: str,
    raw_bytes: bytes,
    allow_ocr: bool = True,
) -> tuple[list[dict], str | None, bool]:
    """Extract text entries from PDF/text/image bytes, falling back to Gemini OCR for scanned PDFs."""
    suffix = Path(file_name).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"source": file_name, "page": page_num, "text": text})
        if pages:
            return pages, None, False
        if not allow_ocr:
            return [], "PDF contains no selectable text (scanned/image-only PDF).", False
        ocr_pages, err = extract_with_gemini_ocr(file_name, raw_bytes, "application/pdf")
        return ocr_pages, err, bool(ocr_pages)

    if suffix in IMAGE_MIME_TYPES:
        if not allow_ocr:
            return [], "Image OCR is disabled.", False
        ocr_pages, err = extract_with_gemini_ocr(file_name, raw_bytes, IMAGE_MIME_TYPES[suffix])
        return ocr_pages, err, bool(ocr_pages)

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return [], None, False
    return [{"source": file_name, "page": None, "text": text}], None, False


# ---------------------------------------------------------------------------
# Chunking & FAISS Vector Index Construction
# ---------------------------------------------------------------------------


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split text into overlapping character chunks aligned to whitespace when possible."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_guard = max(1, chunk_size - chunk_overlap)

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            split_pos = cleaned.rfind("\n", start + step_guard // 2, end)
            if split_pos == -1:
                split_pos = cleaned.rfind(" ", start + step_guard // 2, end)
            if split_pos > start:
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def build_knowledge_base(
    documents: list[dict],
    chunk_size: int,
    chunk_overlap: int,
) -> dict:
    """Chunk documents, generate normalized embeddings, and build a FAISS index."""
    t0 = time.perf_counter()
    chunks: list[dict] = []
    chunk_id = 0

    for doc in documents:
        for piece in chunk_text(doc["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunks.append(
                {
                    "id": chunk_id,
                    "source": doc["source"],
                    "page": doc["page"],
                    "content": piece,
                    "char_count": len(piece),
                    "word_count": len(piece.split()),
                }
            )
            chunk_id += 1

    if not chunks:
        raise ValueError("No readable text was extracted from the provided documents.")

    model = get_embedding_model()
    texts = [c["content"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True).astype("float32")

    dimension = embeddings.shape[1]
    # Inner product on L2-normalized vectors is mathematically equivalent to cosine similarity.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    build_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "chunks": chunks,
        "embeddings": embeddings,
        "index": index,
        "dimension": dimension,
        "build_ms": build_ms,
    }


# ---------------------------------------------------------------------------
# Hybrid Retrieval (BM25 + FAISS + RRF + Cross-Encoder) & Gemini Generation
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens while stripping common stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if tok not in STOPWORDS]


def keyword_search(
    query: str,
    chunks: list[dict],
    candidate_k: int,
) -> tuple[list[dict], list[str]]:
    """Score chunks using BM25-style term frequency and inverse document frequency."""
    query_tokens = tokenize(query)
    if not query_tokens or not chunks:
        return [], query_tokens

    doc_tokens_list = [tokenize(c["content"]) for c in chunks]
    num_docs = len(doc_tokens_list)
    avg_dl = sum(len(t) for t in doc_tokens_list) / max(1, num_docs)

    doc_freq: dict[str, int] = {}
    for q_tok in set(query_tokens):
        doc_freq[q_tok] = sum(1 for d_toks in doc_tokens_list if q_tok in d_toks)

    k1 = 1.5
    b = 0.75
    scored: list[dict] = []

    for chunk, d_toks in zip(chunks, doc_tokens_list):
        if not d_toks:
            continue

        matched_terms = []
        score = 0.0
        dl = len(d_toks)

        for q_tok in set(query_tokens):
            tf = d_toks.count(q_tok)
            if tf == 0:
                continue
            matched_terms.append(q_tok)
            df = doc_freq[q_tok]
            idf = math.log(1 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((tf * (k1 + 1)) / denom)

        if score > 0:
            scored.append(
                {
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "content": chunk["content"],
                    "keyword_score": round(score, 4),
                    "matched_terms": ", ".join(sorted(matched_terms)),
                }
            )

    scored.sort(key=lambda item: item["keyword_score"], reverse=True)
    return scored[:candidate_k], query_tokens


def vector_search(
    query: str,
    kb: dict,
    candidate_k: int,
) -> tuple[list[dict], np.ndarray]:
    """Encode query and retrieve top candidate_k chunks from FAISS."""
    model = get_embedding_model()
    query_embedding = model.encode([query], normalize_embeddings=True).astype("float32")
    k = min(candidate_k, kb["index"].ntotal)
    distances, indices = kb["index"].search(query_embedding, k)

    results: list[dict] = []
    for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        if idx == -1:
            continue
        chunk = kb["chunks"][int(idx)]
        results.append(
            {
                "id": chunk["id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "content": chunk["content"],
                "vector_rank": rank,
                "similarity": float(score),
            }
        )

    return results, query_embedding[0]


def reciprocal_rank_fusion(
    vector_results: list[dict],
    keyword_results: list[dict],
    k: int = 60,
) -> list[dict]:
    """Fuse vector and keyword rankings with Reciprocal Rank Fusion."""
    fused: dict[int, dict] = {}

    def get_entry(item: dict) -> dict:
        cid = item["id"]
        if cid not in fused:
            fused[cid] = {
                "id": cid,
                "source": item["source"],
                "page": item["page"],
                "content": item["content"],
                "char_count": len(item["content"]),
                "rrf_score": 0.0,
                "vector_rank": None,
                "keyword_rank": None,
                "similarity": None,
                "keyword_score": None,
                "matched_terms": "",
            }
        return fused[cid]

    for rank, item in enumerate(vector_results, start=1):
        entry = get_entry(item)
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["vector_rank"] = rank
        entry["similarity"] = item["similarity"]

    for rank, item in enumerate(keyword_results, start=1):
        entry = get_entry(item)
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["keyword_rank"] = rank
        entry["keyword_score"] = item["keyword_score"]
        entry["matched_terms"] = item["matched_terms"]

    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    for rrf_rank, item in enumerate(ranked, start=1):
        item["rrf_rank"] = rrf_rank
    return ranked


def rerank_candidates(
    query: str,
    candidates: list[dict],
    top_k: int,
) -> list[dict]:
    """Score (query, chunk) pairs jointly with a Cross-Encoder model."""
    if not candidates:
        return []

    reranker = get_reranker_model()
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)

    reranked = []
    for item, score in zip(candidates, scores):
        copy = dict(item)
        copy["rerank_score"] = float(score)
        reranked.append(copy)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    for rank, item in enumerate(reranked, start=1):
        item["rerank_rank"] = rank
    return reranked[:top_k]


def build_prompt(query: str, chunks: list[dict]) -> str:
    """Format retrieved chunks and the user question into a grounded Gemini prompt."""
    context = "\n\n".join(
        f"[Chunk {c['id']} | Source: {c['source']}"
        + (f" | Page {c['page']}" if c["page"] else "")
        + f"]\n{c['content']}"
        for c in chunks
    )
    return (
        "Answer the user's question using only the provided context.\n"
        "If the answer cannot be found in the context, say that the information is not available.\n"
        "Cite chunk numbers or source file names where helpful.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query}\n\n"
        "Answer:"
    )


def generate_answer(prompt: str) -> tuple[str | None, str | None]:
    """Generate a grounded answer with Gemini; return (answer, error_message)."""
    try:
        client = genai.Client()
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return response.text or "(Empty response)", None
    except Exception as exc:
        return None, str(exc)


def execute_rag_run(
    query: str,
    kb: dict,
    candidate_k: int,
    top_k: int,
    rrf_k: int,
    similarity_threshold: float,
    use_reranker: bool,
    progress_cb=None,
) -> dict:
    """Execute every stage of the RAG pipeline and record timings and intermediates."""
    chunks = kb["chunks"]
    timings: dict[str, float] = {}

    if progress_cb:
        progress_cb("1/5 Encoding query & running FAISS semantic vector search...")
    t0 = time.perf_counter()
    vec_results, query_vec = vector_search(query, kb, candidate_k=candidate_k)
    timings["vector_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    if progress_cb:
        progress_cb(f"2/5 Scoring {len(chunks)} chunks with BM25 keyword retriever...")
    t0 = time.perf_counter()
    kw_results, query_tokens = keyword_search(query, chunks, candidate_k=candidate_k)
    timings["keyword_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    if progress_cb:
        progress_cb(f"3/5 Fusing vector & keyword rankings via RRF (k={rrf_k})...")
    t0 = time.perf_counter()
    fused_results = reciprocal_rank_fusion(vec_results, kw_results, k=rrf_k)
    timings["rrf_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    if use_reranker:
        if progress_cb:
            progress_cb(f"4/5 Reranking top {min(candidate_k, len(fused_results))} candidates with Cross-Encoder...")
        t0 = time.perf_counter()
        final_candidates = rerank_candidates(query, fused_results[:candidate_k], top_k=top_k)
        timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    else:
        if progress_cb:
            progress_cb("4/5 Skipping Cross-Encoder (using top RRF candidates)...")
        final_candidates = fused_results[:top_k]
        timings["rerank_ms"] = 0.0

    # Keep chunks that pass the semantic similarity threshold or matched via BM25 keywords.
    accepted_chunks = []
    for item in final_candidates:
        sim = item.get("similarity")
        is_accepted = sim is None or sim >= similarity_threshold or item.get("keyword_rank") is not None
        item["status"] = "ACCEPTED" if is_accepted else "REJECTED"
        if is_accepted:
            accepted_chunks.append(item)

    prompt = build_prompt(query, accepted_chunks) if accepted_chunks else ""
    answer = None
    error = None
    if accepted_chunks:
        if progress_cb:
            progress_cb(f"5/5 Generating grounded answer with {GEMINI_MODEL}...")
        t0 = time.perf_counter()
        answer, error = generate_answer(prompt)
        timings["llm_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    else:
        timings["llm_ms"] = 0.0

    timings["total_ms"] = round(sum(timings.values()), 1)

    return {
        "query": query,
        "query_vec": query_vec,
        "query_tokens": query_tokens,
        "vec_results": vec_results,
        "kw_results": kw_results,
        "fused_results": fused_results,
        "final_candidates": final_candidates,
        "accepted_chunks": accepted_chunks,
        "prompt": prompt,
        "answer": answer,
        "error": error,
        "timings": timings,
        "config": {
            "candidate_k": candidate_k,
            "top_k": top_k,
            "rrf_k": rrf_k,
            "similarity_threshold": similarity_threshold,
            "use_reranker": use_reranker,
        },
    }


# ---------------------------------------------------------------------------
# Evaluation Metrics & Visualization Helpers
# ---------------------------------------------------------------------------


def precision_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Return the fraction of top-k retrieved chunks that are relevant."""
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    return sum(1 for cid in top if cid in relevant_ids) / len(top)


def recall_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Return the fraction of all relevant chunks found within the top-k results."""
    if not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    return sum(1 for cid in top if cid in relevant_ids) / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """Return 1/rank for the first relevant chunk found, or 0 if none appear."""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved_ids: list[int], relevant_ids: set[int]) -> float:
    """Compute Average Precision across all relevant hits in the ranked list."""
    if not relevant_ids:
        return 0.0
    hits = 0
    total_precision = 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            hits += 1
            total_precision += hits / rank
    return total_precision / len(relevant_ids)


def format_snippet(text: str, max_len: int = 120) -> str:
    """Collapse whitespace into a single line and truncate for table previews."""
    single_line = " ".join(text.split())
    return single_line if len(single_line) <= max_len else single_line[:max_len] + "..."


def highlight_tokens_html(text: str, tokens: list[str]) -> str:
    """Safely escape text and highlight matched query tokens for display."""
    escaped = html.escape(text)
    unique_tokens = sorted({re.escape(t) for t in tokens if len(t) >= 2}, key=len, reverse=True)
    if not unique_tokens:
        return escaped.replace("\n", "<br>")

    pattern = re.compile(rf"\b({'|'.join(unique_tokens)})\b", re.IGNORECASE)
    highlighted = pattern.sub(
        r"<mark style='background:rgba(255,184,115,0.28);color:#FFB873;border:1px solid rgba(255,184,115,0.45);padding:0 4px;border-radius:4px;'>\1</mark>",
        escaped,
    )
    return highlighted.replace("\n", "<br>")


def style_telemetry_chart(chart: alt.Chart) -> alt.Chart:
    """Apply the Obsidian Telemetry dark palette and typography to Altair charts."""
    return (
        chart.configure(background="#090F11")
        .configure_view(stroke="#3D494C", strokeWidth=1, fill="#171D1E")
        .configure_axis(
            gridColor="#252B2D",
            domainColor="#3D494C",
            tickColor="#3D494C",
            labelColor="#BCC9CD",
            titleColor="#DEE3E6",
            labelFont="Spline Sans Mono, monospace",
            titleFont="Instrument Sans, sans-serif",
        )
        .configure_legend(
            labelColor="#BCC9CD",
            titleColor="#DEE3E6",
            labelFont="Instrument Sans, sans-serif",
            titleFont="Instrument Sans, sans-serif",
        )
    )


def project_embeddings_2d(
    embeddings: np.ndarray,
    query_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Project high-dimensional embeddings (and optional query vector) to 2D via PCA."""
    mean = embeddings.mean(axis=0, keepdims=True)
    centered = embeddings - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]
    coords_2d = centered @ components.T
    if coords_2d.shape[1] < 2:
        coords_2d = np.pad(coords_2d, ((0, 0), (0, 2 - coords_2d.shape[1])))

    query_2d = None
    if query_vec is not None:
        q_centered = query_vec.reshape(1, -1) - mean
        query_2d = (q_centered @ components.T)[0]
        if query_2d.shape[0] < 2:
            query_2d = np.pad(query_2d, (0, 2 - query_2d.shape[0]))
    return coords_2d, query_2d


def find_overlap_prefix(prev_text: str, curr_text: str, min_len: int = 8) -> str:
    """Return overlapping suffix/prefix shared between consecutive chunks."""
    max_check = min(len(prev_text), len(curr_text))
    for length in range(max_check, min_len - 1, -1):
        if prev_text.endswith(curr_text[:length]):
            return curr_text[:length]
    return ""


# ---------------------------------------------------------------------------
# Theme Styling & Reusable UI Components
# ---------------------------------------------------------------------------


def inject_custom_css() -> None:
    """Inject the Obsidian Telemetry dark theme fonts, colors, and widget CSS."""
    st.markdown(
        """
        <link href="https://fonts.googleapis.com/css2?family=Alatsi&family=Instrument+Sans:wght@400;500;600;700&family=Spline+Sans+Mono:wght@400;500;600&display=swap" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block" rel="stylesheet">
        <style>
        html, body {
            font-family: 'Instrument Sans', sans-serif;
            color: #DEE3E6;
        }
        .stApp {
            background-color: #0E1416;
            color: #DEE3E6;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #090F11 !important;
            border-right: 1px solid #3D494C !important;
        }
        [data-testid="stSidebarHeader"] {
            margin-bottom: 0 !important;
            height: auto !important;
            min-height: 0 !important;
        }
        [data-testid="stMarkdownContainer"] hr {
            margin: 0 !important;
        }
        @media (min-width: 768px) {
            section[data-testid="stSidebar"][data-collapsed="false"] {
                width: 18% !important;
                min-width: 18% !important;
                max-width: 18% !important;
            }
        }
        .block-container {
            padding-top: 3.25rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 85% !important;
        }
        h1, h2 {
            font-family: 'Alatsi', sans-serif !important;
            letter-spacing: -0.25px;
            color: #DEE3E6;
        }
        code, pre, .obs-mono {
            font-family: 'Spline Sans Mono', monospace !important;
        }
        .obs-topbar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 16px;
            border-bottom: 1px solid #3D494C;
        }
        .obs-topbar-left {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }
        .obs-pill-primary {
            font-family: 'Spline Sans Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            letter-spacing: 0.4px;
            padding: 4px 10px;
            border-radius: 9999px;
            background: #252B2D;
            border: 1px solid #3D494C;
            color: #4CD7F6;
        }
        .obs-pill-sub {
            font-family: 'Spline Sans Mono', monospace;
            font-size: 11px;
            color: #BCC9CD;
        }
        .obs-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: 'Spline Sans Mono', monospace;
            font-size: 11px;
            padding: 5px 10px;
            border-radius: 8px;
            background: #171D1E;
            border: 1px solid #3D494C;
            color: #DEE3E6;
        }
        .obs-sidebar-brand {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 12px;
            margin-bottom: 12px;
            border-bottom: 1px solid #3D494C;
        }
        .obs-brand-icon {
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: #252B2D;
            border: 1px solid #3D494C;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #4CD7F6;
            font-size: 18px;
        }
        .obs-status-badge {
            font-family: 'Spline Sans Mono', monospace;
            font-size: 11px;
            padding: 3px 9px;
            border-radius: 9999px;
            background: #1B2122;
            border: 1px solid #3D494C;
            color: #BCC9CD;
        }
        .obs-status-badge.indexed {
            border-color: #4CD7F6;
            color: #4CD7F6;
        }
        .st-key-hero_box {
            background-color: #090F11 !important;
            background-image: radial-gradient(rgba(76, 215, 246, 0.14) 1px, transparent 1px) !important;
            background-size: 20px 20px !important;
            border: 1px solid #3D494C !important;
            border-radius: 16px !important;
            padding: 1.5rem 1.75rem !important;
            margin-bottom: 1.1rem !important;
        }
        .st-key-hero_box h1 {
            margin: 0 0 0.45rem 0 !important;
            font-size: 2.35rem !important;
            line-height: 1.15 !important;
            font-weight: 400 !important;
            color: #DEE3E6 !important;
        }
        .st-key-hero_box p {
            margin: 0 !important;
            color: #BCC9CD !important;
            font-size: 0.96rem !important;
            line-height: 1.55 !important;
            max-width: 44rem !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #171D1E !important;
            border: 1px dashed #3D494C !important;
            border-radius: 12px !important;
            padding: 16px 14px !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            gap: 8px !important;
            transition: border-color 120ms ease-out !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #4CD7F6 !important;
        }
        [data-testid="stFileUploaderDropzone"]::before {
            content: "cloud_upload";
            font-family: 'Material Symbols Outlined';
            font-size: 20px;
            width: 40px;
            height: 40px;
            border-radius: 9999px;
            background: #252B2D;
            border: 1px solid #3D494C;
            color: #4CD7F6;
            display: flex;
            align-items: center;
            justify-content: center;
            order: 1;
            flex-shrink: 0;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            order: 2 !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            text-align: center !important;
            margin: 0 !important;
            padding: 0 !important;
            width: 100% !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"]::before {
            content: "Drop files here to index";
            display: block;
            font-family: 'Instrument Sans', sans-serif;
            font-size: 12px;
            font-weight: 500;
            color: #DEE3E6;
            margin-bottom: 3px;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploaderDropzoneInstructions"] span {
            font-family: 'Spline Sans Mono', monospace !important;
            font-size: 11px !important;
            color: #BCC9CD !important;
            white-space: normal !important;
            text-align: center !important;
            line-height: 1.4 !important;
        }
        [data-testid="stFileUploaderDropzone"] > :has(button) {
            order: 3 !important;
            margin-top: 2px !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #252B2D !important;
            color: #DEE3E6 !important;
            border: 1px solid #3D494C !important;
            border-radius: 8px !important;
            font-family: 'Instrument Sans', sans-serif !important;
            font-size: 12px !important;
            font-weight: 500 !important;
            padding: 4px 14px !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            border-color: #4CD7F6 !important;
            color: #4CD7F6 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover * {
            color: #4CD7F6 !important;
        }
        .obs-icon {
            font-family: 'Material Symbols Outlined';
            font-weight: normal;
            font-style: normal;
            font-size: 20px;
            line-height: 1;
            display: inline-block;
            color: #4CD7F6;
            vertical-align: middle;
        }
        .obs-bench-table {
            width: 100%;
            border-collapse: collapse;
            background: #171D1E;
            border: 1px solid #3D494C;
            border-radius: 12px;
            overflow: hidden;
        }
        .obs-bench-table thead tr {
            background: #1B2122;
            border-bottom: 1px solid #3D494C;
        }
        .obs-bench-table th {
            padding: 12px 16px;
            text-align: left;
            font-family: 'Instrument Sans', sans-serif;
            font-size: 12px;
            font-weight: 600;
            color: #DEE3E6;
            white-space: nowrap;
        }
        .obs-bench-table td {
            padding: 12px 16px;
            border-top: 1px solid #3D494C;
            font-family: 'Spline Sans Mono', monospace;
            font-size: 13px;
            color: #BCC9CD;
            vertical-align: top;
        }
        .obs-bench-table td.wrap-cell {
            font-family: 'Instrument Sans', sans-serif;
            color: #DEE3E6;
            white-space: normal;
            word-break: break-word;
            line-height: 1.45;
        }
        .obs-bench-table td.nowrap-cell {
            white-space: nowrap;
        }
        .obs-bench-table td.strategy-cell {
            font-family: 'Instrument Sans', sans-serif;
            color: #DEE3E6;
        }
        .obs-bench-table tr.highlight-row {
            background: #1B2122;
        }
        .obs-bench-table tr.highlight-row td {
            color: #4CD7F6;
            font-weight: 600;
        }
        .obs-bento {
            background: #171D1E;
            border: 1px solid #3D494C;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            min-height: 215px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: border-color 120ms ease-out, background-color 120ms ease-out;
        }
        .obs-bento:hover {
            border-color: #4CD7F6;
            background: #1B2122;
        }
        .obs-bento-title {
            font-family: 'Instrument Sans', sans-serif;
            font-size: 1.05rem;
            font-weight: 600;
            color: #DEE3E6;
            margin-bottom: 0.35rem;
        }
        .obs-bento-desc {
            font-size: 0.84rem;
            line-height: 1.5;
            color: #BCC9CD;
            margin-bottom: 0.85rem;
        }
        .obs-micro-box {
            background: #090F11;
            border: 1px solid #3D494C;
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
            font-family: 'Spline Sans Mono', monospace;
            font-size: 11px;
            color: #DEE3E6;
        }
        .obs-pipeline-flow {
            display: flex;
            align-items: stretch;
            gap: 0.45rem;
            margin: 0.25rem 0 1.15rem 0;
            flex-wrap: wrap;
        }
        .obs-pipeline-step {
            flex: 1 1 155px;
            background: #090F11;
            border: 1px solid #3D494C;
            border-radius: 12px;
            padding: 0.65rem 0.85rem;
        }
        .obs-pipeline-step.active {
            border-color: rgba(76, 215, 246, 0.55);
            background: linear-gradient(180deg, rgba(76, 215, 246, 0.08), #090F11);
        }
        .obs-pipeline-arrow {
            display: flex;
            align-items: center;
            font-size: 1rem;
            color: #869397;
            padding: 0 0.1rem;
        }
        .obs-stage-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
            color: #BCC9CD;
            margin-bottom: 0.25rem;
        }
        .obs-stage-pill {
            font-family: 'Spline Sans Mono', monospace;
            font-size: 10px;
            font-weight: 600;
            padding: 2px 7px;
            border-radius: 9999px;
            background: #1B2122;
            border: 1px solid #3D494C;
            color: #BCC9CD;
        }
        .obs-stage-pill.done {
            background: #1E4D58;
            border-color: #4CD7F6;
            color: #4CD7F6;
        }
        .obs-stage-detail {
            font-family: 'Spline Sans Mono', monospace;
            font-size: 12px;
            font-weight: 500;
            color: #DEE3E6;
        }
        .obs-answer-box {
            background: #171D1E;
            border: 1px solid #3D494C;
            border-left: 4px solid #4CD7F6;
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 0.8rem;
            color: #DEE3E6;
        }
        .obs-chunk-card {
            background: #171D1E;
            border: 1px solid #3D494C;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            line-height: 1.6;
            font-size: 0.92rem;
            color: #DEE3E6;
        }
        .obs-chunk-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: #DEE3E6;
        }
        .obs-chunk-card-footer {
            margin-top: 0.65rem;
            padding-top: 0.45rem;
            border-top: 1px solid #3D494C;
            display: flex;
            justify-content: space-between;
            font-family: 'Spline Sans Mono', monospace;
            font-size: 11px;
        }
        button[kind="primary"],
        button[data-testid="stBaseButton-primary"],
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #4CD7F6 !important;
            color: #003640 !important;
            border: none !important;
            padding: 8px 24px !important;
            min-height: 38px !important;
            font-family: 'Instrument Sans', sans-serif !important;
            font-size: 13px !important;
            line-height: 18px !important;
            letter-spacing: 0.1px !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
            transition: background-color 120ms ease-out, transform 120ms ease-out !important;
        }
        button[kind="primary"] *,
        button[data-testid="stBaseButton-primary"] *,
        div[data-testid="stFormSubmitButton"] > button * {
            color: #003640 !important;
        }
        button[kind="primary"] p,
        button[data-testid="stBaseButton-primary"] p,
        div[data-testid="stFormSubmitButton"] > button p {
            font-family: 'Instrument Sans', sans-serif !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            line-height: 18px !important;
            margin: 0 !important;
        }
        button[kind="primary"] .stMarkdownEllipsis,
        button[data-testid="stBaseButton-primary"] .stMarkdownEllipsis {
            overflow: visible !important;
            text-overflow: clip !important;
            white-space: nowrap !important;
        }
        button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #A1CEDB !important;
            color: #003640 !important;
        }
        button[kind="primary"]:active,
        button[data-testid="stBaseButton-primary"]:active {
            transform: scale(0.99) !important;
        }
        .st-key-hero_cta {
            display: flex !important;
            justify-content: flex-end !important;
            align-items: center !important;
        }
        .st-key-btn_sample [data-testid="stIconMaterial"] {
            color: #4CD7F6 !important;
        }
        .st-key-btn_reset button {
            min-height: 28px !important;
            height: 28px !important;
            width: 28px !important;
            padding: 0 !important;
            background-color: #1B2122 !important;
        }
        button[kind="secondary"] {
            background-color: #252B2D !important;
            color: #DEE3E6 !important;
            border: 1px solid #3D494C !important;
            border-radius: 8px !important;
        }
        button[kind="secondary"]:hover {
            border-color: #4CD7F6 !important;
            color: #4CD7F6 !important;
        }
        /* Obsidian Tablist styling inside hero and segmented controls */
        .st-key-hero_nav [data-testid="stButtonGroup"] {
            background: #1B2122 !important;
            border: 1px solid #3D494C !important;
            border-radius: 8px !important;
            padding: 4px !important;
            gap: 4px !important;
            width: fit-content !important;
        }
        .st-key-hero_nav [data-testid="stButtonGroup"] button {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            border-radius: 6px !important;
            padding: 6px 14px !important;
            color: #BCC9CD !important;
            font-weight: 600 !important;
            font-size: 13px !important;
        }
        .st-key-hero_nav [data-testid="stButtonGroup"] button * {
            color: #BCC9CD !important;
        }
        .st-key-hero_nav [data-testid="stButtonGroup"] button:hover * {
            color: #DEE3E6 !important;
        }
        .st-key-hero_nav [data-testid="stButtonGroup"] button[aria-pressed="true"],
        .st-key-hero_nav [data-testid="stButtonGroup"] button[data-selected="true"],
        .st-key-hero_nav [data-testid="stButtonGroup"] button[aria-checked="true"],
        .st-key-hero_nav button[kind="segmented_controlActive"],
        .st-key-hero_nav button[data-testid="stBaseButton-segmented_controlActive"] {
            background: #252B2D !important;
            border: none !important;
            box-shadow: none !important;
            border-radius: 6px !important;
            color: #4CD7F6 !important;
        }
        .st-key-hero_nav [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        .st-key-hero_nav [data-testid="stButtonGroup"] button[data-selected="true"] *,
        .st-key-hero_nav [data-testid="stButtonGroup"] button[aria-checked="true"] *,
        .st-key-hero_nav button[kind="segmented_controlActive"] *,
        .st-key-hero_nav button[data-testid="stBaseButton-segmented_controlActive"] * {
            color: #4CD7F6 !important;
        }
        /* Force Obsidian cyan (#4CD7F6) across sliders, checkboxes, tags, pills, and focus rings */
        * {
            accent-color: #4CD7F6;
        }
        [data-testid="stSlider"] {
            padding-top: 0 !important;
            padding-bottom: 4px !important;
        }
        [data-testid="stSlider"] [data-testid="stSliderThumbValue"],
        [data-testid="stSlider"] [data-testid="stSliderTickBar"] {
            display: none !important;
        }
        [data-testid="stSlider"] div:has(> div > [data-testid="stSliderThumbValue"]),
        [data-testid="stSlider"] div[data-orientation="horizontal"] > div[data-orientation="horizontal"] {
            padding-top: 8px !important;
            padding-bottom: 8px !important;
        }
        [data-testid="stSlider"] div:has(> div > [data-testid="stSliderThumbValue"]) > div:first-child,
        [data-testid="stSlider"] div[data-orientation="horizontal"] > div[data-orientation="horizontal"] > div:first-child {
            height: 6px !important;
            border-radius: 9999px !important;
            background-color: #252B2D !important;
        }
        [data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]),
        [data-testid="stSlider"] div[data-orientation="horizontal"] > div[data-orientation="horizontal"] > div:nth-child(2) {
            width: 14px !important;
            height: 14px !important;
            background-color: #4CD7F6 !important;
            border: 2px solid #090F11 !important;
            box-shadow: none !important;
        }
        [data-testid="stCheckbox"] label:has(input:checked) span[data-baseweb="checkbox"],
        [data-testid="stCheckbox"] input:checked + div {
            background-color: #4CD7F6 !important;
            border-color: #4CD7F6 !important;
        }
        [data-baseweb="tag"] {
            background-color: #1E4D58 !important;
            border: 1px solid #4CD7F6 !important;
            color: #4CD7F6 !important;
        }
        [data-baseweb="tag"] * {
            color: #4CD7F6 !important;
        }
        [data-testid="stButtonGroup"] button[data-variant="pills"][aria-pressed="true"],
        [data-testid="stButtonGroup"] button[data-variant="pills"][data-selected="true"],
        [data-testid="stButtonGroup"] button[kind="pillsActive"],
        [data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] {
            background-color: #1E4D58 !important;
            border-color: #4CD7F6 !important;
            color: #4CD7F6 !important;
        }
        [data-testid="stButtonGroup"] button[data-variant="pills"][aria-pressed="true"] *,
        [data-testid="stButtonGroup"] button[data-variant="pills"][data-selected="true"] *,
        [data-testid="stButtonGroup"] button[kind="pillsActive"] *,
        [data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] * {
            color: #4CD7F6 !important;
        }
        [data-baseweb="input"]:focus-within,
        [data-baseweb="select"] > div:focus-within {
            border-color: #4CD7F6 !important;
            box-shadow: 0 0 0 1px #4CD7F6 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_studio_slider(
    label: str,
    min_val: float,
    max_val: float,
    step: float,
    key: str,
    default: float | None = None,
    fmt: str = "{}",
):
    """Render an Obsidian Telemetry slider with cyan track fill and right-aligned value."""
    if default is not None:
        st.session_state.setdefault(key, default)
    cur_val = min(max_val, max(min_val, st.session_state[key]))
    st.session_state[key] = cur_val
    pct = 100.0 * (cur_val - min_val) / max(1e-9, (max_val - min_val))
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;margin:6px 0 0 0;">
            <span style="font-size:12px;font-weight:500;color:#DEE3E6;">{html.escape(label)}</span>
            <span class="obs-mono" style="font-size:13px;font-weight:500;color:#4CD7F6;font-variant-numeric:tabular-nums;">{fmt.format(cur_val)}</span>
        </div>
        <style>
        .st-key-{key} div:has(> div > [data-testid="stSliderThumbValue"]) > div:first-child,
        .st-key-{key} div[data-orientation="horizontal"] > div[data-orientation="horizontal"] > div:first-child {{
            background: linear-gradient(to right, #4CD7F6 0%, #4CD7F6 {pct:.2f}%, #252B2D {pct:.2f}%, #252B2D 100%) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return st.slider(label, min_val, max_val, step=step, key=key, label_visibility="collapsed")


def render_telemetry_table(
    headers: list[str],
    rows: list[list[object]],
    wrap_cols: set[int] | None = None,
) -> None:
    """Render a full-width non-scrolling Obsidian Telemetry HTML table."""
    wrap_set = wrap_cols or set()
    head_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = []
        for idx, val in enumerate(row):
            cls = "wrap-cell" if idx in wrap_set else "nowrap-cell"
            text = "-" if val is None or val == "" else str(val)
            cells.append(f'<td class="{cls}">{html.escape(text)}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    st.markdown(
        f"""
        <table class="obs-bench-table" style="margin-bottom: 1rem;">
            <thead><tr>{head_html}</tr></thead>
            <tbody>{"".join(body_rows)}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


def render_telemetry_topbar(
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    rrf_k: int,
) -> None:
    """Render the top studio header bar showing active stack and chunk/RRF settings."""
    st.markdown(
        f"""
        <div class="obs-topbar">
            <div class="obs-topbar-left">
                <span class="obs-pill-primary">INTERACTIVE AI STUDIO</span>
                <span class="obs-pill-sub">FAISS + BM25 + RRF + CROSS-ENCODER</span>
            </div>
            <div class="obs-topbar-left">
                <span class="obs-chip">
                    <span class="obs-icon" style="font-size:16px;color:#FFB873;">tune</span>
                    <span>{chunk_size}c / {chunk_overlap}ov · Top-{top_k} · k={rrf_k}</span>
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_box(
    indexed: bool,
    tab_options: list[str],
    nav_key: str,
    doc_count: int = 0,
    chunk_count: int = 0,
    avg_chars: int = 0,
    dimension: int = 384,
) -> tuple[bool, str]:
    """Render the dot-grid Hero Studio Banner with CTA button and embedded tablist."""
    clicked_sample = False
    with st.container(border=False, key="hero_box"):
        col_left, col_right = st.columns([2.5, 1.3], vertical_alignment="center")
        with col_left:
            badge_html = (
                f"<div style='margin-bottom:8px;'><span class='obs-pill-primary'>"
                f"INDEXED · {doc_count} DOC(S) · {chunk_count} CHUNKS · {dimension}D FAISS · AVG {avg_chars} CHARS"
                f"</span></div>"
                if indexed
                else ""
            )
            st.markdown(
                f"""
                {badge_html}
                <h1>RAG Pipeline Explorer &amp; Evaluator</h1>
                <p>Upload any PDF or document, inspect overlapping chunks and the 2D vector space, trace hybrid retrieval live, and benchmark retrieval quality.</p>
                """,
                unsafe_allow_html=True,
            )
        with col_right:
            if not indexed:
                with st.container(border=False, key="hero_cta"):
                    clicked_sample = st.button(
                        "Load Sample Policy Docs & Try Now",
                        icon=":material/bolt:",
                        type="primary",
                        width="content",
                    )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        with st.container(border=False, key="hero_nav"):
            active_tab = st.segmented_control(
                "RAG Pipeline Views",
                options=tab_options,
                default=tab_options[0],
                label_visibility="collapsed",
                key=nav_key,
            )
    return clicked_sample, (active_tab or tab_options[0])


def render_pipeline_banner(kb: dict, last_run: dict | None) -> None:
    """Render the 5-stage horizontal pipeline status tracker with live timings."""
    timings = last_run["timings"] if last_run else None
    stages = [
        ("1. Parse & Chunk", "DONE", f"{len(kb['chunks'])} chunks ready", True),
        ("2. Vector Store", "DONE", f"{kb['index'].ntotal} vecs ({kb['build_ms']} ms)", True),
        (
            "3. Hybrid Search",
            "DONE" if timings else "READY",
            f"Vec {timings['vector_ms']} ms · BM25 {timings['keyword_ms']} ms"
            if timings
            else "FAISS + BM25 waiting",
            bool(timings),
        ),
        (
            "4. RRF + Rerank",
            "DONE" if timings else "READY",
            f"RRF {timings['rrf_ms']} ms · Rerank {timings['rerank_ms']} ms"
            if timings
            else "Fusion & Cross-Encoder",
            bool(timings),
        ),
        (
            "5. Gemini LLM",
            "DONE" if timings else "READY",
            f"Generated in {timings['llm_ms']} ms" if timings else GEMINI_MODEL,
            bool(timings),
        ),
    ]

    parts = []
    for idx, (title, badge, detail, is_done) in enumerate(stages):
        step_cls = "obs-pipeline-step active" if is_done else "obs-pipeline-step"
        pill_cls = "obs-stage-pill done" if is_done else "obs-stage-pill"
        parts.append(
            f"""
            <div class="{step_cls}">
                <div class="obs-stage-top">
                    <span>{html.escape(title)}</span>
                    <span class="{pill_cls}">{badge}</span>
                </div>
                <div class="obs-stage-detail">{html.escape(detail)}</div>
            </div>
            """
        )
        if idx < len(stages) - 1:
            parts.append('<div class="obs-pipeline-arrow">→</div>')

    st.markdown(f'<div class="obs-pipeline-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def _run_query_with_status(
    query: str,
    kb: dict,
    candidate_k: int,
    top_k: int,
    rrf_k: int,
    similarity_threshold: float,
    use_reranker: bool,
) -> dict:
    """Execute RAG pipeline inside a live expandable Streamlit status trace."""
    with st.status("Running Hybrid RAG Pipeline...", expanded=True) as status:
        run_data = execute_rag_run(
            query,
            kb,
            candidate_k,
            top_k,
            rrf_k,
            similarity_threshold,
            use_reranker,
            progress_cb=status.write,
        )
        total_ms = run_data["timings"]["total_ms"]
        status.update(
            label=f"Pipeline completed in {total_ms} ms ({len(run_data['accepted_chunks'])} chunks retrieved)",
            state="complete",
            expanded=False,
        )
    return run_data


# ---------------------------------------------------------------------------
# Tab Views (Ask & Live Pipeline, Chunk Inspector, 2D Vector Map, Benchmarks)
# ---------------------------------------------------------------------------


def render_ask_tab(
    kb: dict,
    candidate_k: int,
    top_k: int,
    rrf_k: int,
    similarity_threshold: float,
    use_reranker: bool,
) -> None:
    """Render interactive Q&A, cited chunks, and step-by-step retrieval inspection."""
    chunks = kb["chunks"]
    st.subheader("Interactive Q&A & Behind-the-Scenes Retrieval")

    is_sample = st.session_state.get("loaded_source") == "sample"
    suggested_questions = (
        [
            "What are the VPN and MFA requirements?",
            "How many annual leave days are available?",
            "What is the maternity and paternity leave policy?",
        ]
        if is_sample
        else [
            "Summarize the main points of the uploaded document",
            "What key requirements or rules are mentioned?",
            "List any important numbers, dates, or targets",
        ]
    )

    st.caption("Quick test questions (click a pill to run immediately):")
    picked_pill = st.pills(
        "Suggested questions",
        options=suggested_questions,
        label_visibility="collapsed",
        key="suggested_question_pill",
    )

    query_to_run = None
    if picked_pill and picked_pill != st.session_state.get("last_clicked_pill"):
        st.session_state["last_clicked_pill"] = picked_pill
        st.session_state["ask_query_input"] = picked_pill
        query_to_run = picked_pill

    with st.form("ask_rag_form", clear_on_submit=False):
        col_q, col_btn = st.columns([5, 1])
        with col_q:
            query = st.text_input(
                "Ask anything about your documents",
                key="ask_query_input",
                placeholder="Type a question and press Enter or click Run Pipeline...",
            )
        with col_btn:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Run Pipeline", type="primary", width="stretch")

    if submitted and query.strip():
        query_to_run = query.strip()

    if query_to_run:
        run_data = _run_query_with_status(
            query_to_run, kb, candidate_k, top_k, rrf_k, similarity_threshold, use_reranker
        )
        st.session_state["last_run"] = run_data
        st.session_state.setdefault("qa_history", []).append(run_data)

    history = st.session_state.get("qa_history", [])
    if len(history) > 1:
        selected_idx = st.selectbox(
            "Conversation Run History",
            options=list(range(len(history) - 1, -1, -1)),
            format_func=lambda idx: f"Run {idx + 1}: {history[idx]['query']} ({history[idx]['timings']['total_ms']} ms)",
            key="history_selector",
        )
        active_run = history[selected_idx]
    else:
        active_run = st.session_state.get("last_run")

    if not active_run:
        st.info("Click one of the quick question pills above or ask your own question to watch every RAG stage run live.")
        return

    st.divider()

    st.markdown("### Grounded Answer & Interactive Citations")
    if not active_run["accepted_chunks"]:
        st.warning("No chunks passed the similarity/relevance filter.")
    else:
        if active_run["error"]:
            st.warning(
                f"Gemini API call could not complete (`{active_run['error']}`). "
                "Retrieved context chunks are still available below."
            )
        else:
            st.markdown('<div class="obs-answer-box">', unsafe_allow_html=True)
            st.markdown(active_run["answer"])
            st.markdown("</div>", unsafe_allow_html=True)

        accepted_map = {c["id"]: c for c in active_run["accepted_chunks"]}
        st.caption("Click any cited chunk below to inspect its exact text and highlighted keyword matches:")
        selected_cite_id = st.pills(
            "Cited chunks",
            options=list(accepted_map.keys()),
            default=active_run["accepted_chunks"][0]["id"],
            format_func=lambda cid: (
                f"Chunk {cid} · {accepted_map[cid]['source']}"
                + (f" p.{accepted_map[cid]['page']}" if accepted_map[cid].get("page") else "")
            ),
            label_visibility="collapsed",
            key="cited_chunk_pill",
        )

        if selected_cite_id is not None and selected_cite_id in accepted_map:
            cited = accepted_map[selected_cite_id]
            char_count = cited.get("char_count", len(cited["content"]))
            highlighted = highlight_tokens_html(cited["content"], active_run["query_tokens"])
            page_note = f"Page {cited['page']}" if cited.get("page") else "Text"
            st.markdown(
                f"""
                <div class="obs-chunk-card">
                    <div class="obs-chunk-card-header">
                        <span>Chunk #{cited['id']:02d} · {html.escape(cited['source'])}</span>
                        <span class="obs-mono" style="color:#4CD7F6;font-size:11px;">{char_count} chars · {page_note}</span>
                    </div>
                    <div>{highlighted}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Inspect Exact Prompt Sent to Gemini"):
            st.code(active_run["prompt"], language="text")

    st.divider()

    st.markdown("### Behind the Scenes: Step-by-Step Retrieval Inspector")
    q_preview = ", ".join(f"{v:.4f}" for v in active_run["query_vec"][:8])
    st.caption(
        f"Query embedding (first 8 dims): `[{q_preview}, ...]` · "
        f"Extracted keywords: `{active_run['query_tokens']}`"
    )

    stage_view = st.segmented_control(
        "Inspect pipeline stage",
        options=[
            "Score & Rank Comparison",
            "Vector vs Keyword",
            "RRF Math Breakdown",
            "Cross-Encoder Reranking",
        ],
        default="Score & Rank Comparison",
        key="stage_view_selector",
    )

    fused = active_run["fused_results"]
    cfg = active_run["config"]

    if stage_view == "Score & Rank Comparison":
        top_fused = fused[: cfg["candidate_k"]]
        if not top_fused:
            st.info("No candidate chunks were retrieved for this query.")
        else:
            chart_rows = []
            for r in top_fused:
                if r["similarity"] is not None:
                    chart_rows.append(
                        {"Chunk": f"Chunk {r['id']}", "Metric": "Vector Similarity", "Score": r["similarity"]}
                    )
                if r["keyword_score"] is not None:
                    max_kw = max((x["keyword_score"] or 0.0) for x in top_fused) or 1.0
                    chart_rows.append(
                        {
                            "Chunk": f"Chunk {r['id']}",
                            "Metric": "Keyword Score (normalized)",
                            "Score": (r["keyword_score"] / max_kw),
                        }
                    )
            if chart_rows:
                chart_df = pd.DataFrame(chart_rows)
                chart = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Chunk:N", sort=None),
                        y=alt.Y("Score:Q", title="Normalized Score (0–1)"),
                        color=alt.Color(
                            "Metric:N",
                            scale=alt.Scale(
                                domain=["Vector Similarity", "Keyword Score (normalized)"],
                                range=["#4CD7F6", "#FFB873"],
                            ),
                        ),
                        xOffset="Metric:N",
                        tooltip=["Chunk", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                    )
                    .properties(height=280)
                )
                st.altair_chart(style_telemetry_chart(chart), width="stretch")

            st.markdown("**Inspect Any Candidate Chunk in Detail**")
            inspect_id = st.selectbox(
                "Select a candidate chunk to trace how its scores were calculated",
                options=[r["id"] for r in top_fused],
                format_func=lambda cid: f"Chunk {cid} — {chunks[cid]['source']}",
                key="trace_chunk_picker",
            )
            chosen = next(r for r in top_fused if r["id"] == inspect_id)
            k_val = cfg["rrf_k"]
            vec_part = f"1/({k_val}+{chosen['vector_rank']}) = {1/(k_val+chosen['vector_rank']):.5f}" if chosen["vector_rank"] else "0 (not in vector top-K)"
            kw_part = f"1/({k_val}+{chosen['keyword_rank']}) = {1/(k_val+chosen['keyword_rank']):.5f}" if chosen["keyword_rank"] else "0 (not matched)"

            c1, c2, c3 = st.columns(3)
            c1.metric("Vector Rank / Sim", f"#{chosen['vector_rank'] or '-'} ({chosen['similarity']:.4f})" if chosen["similarity"] is not None else "Not ranked")
            c2.metric("Keyword Rank / Score", f"#{chosen['keyword_rank'] or '-'} ({chosen['keyword_score']})" if chosen["keyword_score"] is not None else "Not matched")
            c3.metric("Combined RRF Score", f"{chosen['rrf_score']:.5f}")

            st.write(f"**RRF Calculation:** Vector `{vec_part}` + Keyword `{kw_part}`")
            st.markdown(
                highlight_tokens_html(chosen["content"], active_run["query_tokens"]),
                unsafe_allow_html=True,
            )

    elif stage_view == "Vector vs Keyword":
        st.markdown("**Semantic Vector Search (FAISS)**")
        if active_run["vec_results"]:
            render_telemetry_table(
                headers=["Rank", "Chunk ID", "Similarity", "Source", "Snippet"],
                rows=[
                    [
                        r["vector_rank"],
                        r["id"],
                        f"{r['similarity']:.4f}",
                        r["source"],
                        format_snippet(r["content"], 200),
                    ]
                    for r in active_run["vec_results"]
                ],
                wrap_cols={3, 4},
            )
        else:
            st.write("No vector matches.")

        st.markdown("**Keyword Search (BM25-style)**")
        if active_run["kw_results"]:
            render_telemetry_table(
                headers=["Rank", "Chunk ID", "Score", "Matched Terms", "Snippet"],
                rows=[
                    [
                        rank,
                        r["id"],
                        r["keyword_score"],
                        r["matched_terms"],
                        format_snippet(r["content"], 200),
                    ]
                    for rank, r in enumerate(active_run["kw_results"], start=1)
                ],
                wrap_cols={3, 4},
            )
        else:
            st.write("No keyword matches.")

    elif stage_view == "RRF Math Breakdown":
        st.latex(
            r"\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{vector}}(d)} + \frac{1}{k + \text{rank}_{\text{keyword}}(d)}"
        )
        st.caption(f"Using RRF constant k = {cfg['rrf_k']}")
        render_telemetry_table(
            headers=["RRF Rank", "Chunk ID", "RRF Score", "Vector Rank", "Keyword Rank", "Similarity", "Keyword Score"],
            rows=[
                [
                    r["rrf_rank"],
                    r["id"],
                    round(r["rrf_score"], 6),
                    r["vector_rank"],
                    r["keyword_rank"],
                    round(r["similarity"], 4) if r["similarity"] is not None else None,
                    r["keyword_score"],
                ]
                for r in fused[: cfg["candidate_k"]]
            ],
        )

    elif stage_view == "Cross-Encoder Reranking":
        if not cfg["use_reranker"]:
            st.info("Cross-Encoder reranking was disabled for this run. Enable it in the sidebar to see rerank scores.")
        else:
            st.caption(
                f"Model: `{RERANKER_MODEL_NAME}` — scores `(query, chunk)` jointly (logits > 0 indicate strong relevance)."
            )
            reranked = active_run["final_candidates"]
            render_telemetry_table(
                headers=["Final Rank", "Prev RRF Rank", "Rank Shift", "Chunk ID", "Rerank Score", "Status", "Source", "Snippet"],
                rows=[
                    [
                        r["rerank_rank"],
                        r["rrf_rank"],
                        r["rrf_rank"] - r["rerank_rank"],
                        r["id"],
                        round(r["rerank_score"], 4),
                        r["status"],
                        r["source"],
                        format_snippet(r["content"], 180),
                    ]
                    for r in reranked
                ],
                wrap_cols={6, 7},
            )

            if reranked:
                score_chart = (
                    alt.Chart(
                        pd.DataFrame(
                            [
                                {
                                    "Chunk": f"Chunk {r['id']} (#{r['rerank_rank']})",
                                    "Rerank Score": r["rerank_score"],
                                    "Relevance": "Positive" if r["rerank_score"] >= 0 else "Negative",
                                }
                                for r in reranked
                            ]
                        )
                    )
                    .mark_bar()
                    .encode(
                        x=alt.X("Chunk:N", sort=None),
                        y=alt.Y("Rerank Score:Q"),
                        color=alt.Color(
                            "Relevance:N",
                            scale=alt.Scale(domain=["Positive", "Negative"], range=["#10B981", "#FFB4AB"]),
                        ),
                        tooltip=["Chunk", alt.Tooltip("Rerank Score:Q", format=".4f")],
                    )
                    .properties(height=240)
                )
                st.altair_chart(style_telemetry_chart(score_chart), width="stretch")


def render_chunks_tab(kb: dict, chunk_size: int, chunk_overlap: int) -> None:
    """Render the chunk filter table, full-text inspector with overlap highlights, and size chart."""
    chunks = kb["chunks"]
    unique_sources = sorted({c["source"] for c in chunks})

    st.subheader("Interactive Chunking Explorer")
    st.write(
        f"Split **{len(unique_sources)}** document(s) into **{len(chunks)}** overlapping chunks "
        f"(`chunk_size={chunk_size}`, `chunk_overlap={chunk_overlap}`)."
    )

    f1, f2 = st.columns([1, 2])
    with f1:
        source_filter = st.multiselect("Filter by source file", options=unique_sources, default=unique_sources)
    with f2:
        text_filter = st.text_input("Search inside chunks", placeholder="Filter chunks containing a keyword...")

    filtered = [
        c
        for c in chunks
        if c["source"] in source_filter and (not text_filter.strip() or text_filter.lower() in c["content"].lower())
    ]

    if not filtered:
        st.info("No chunks match your current filter.")
        return

    chunk_df = pd.DataFrame(
        [
            {
                "Chunk ID": c["id"],
                "Source": c["source"],
                "Page": c["page"],
                "Chars": c["char_count"],
                "Words": c["word_count"],
                "Preview": format_snippet(c["content"], 120),
            }
            for c in filtered
        ]
    )

    st.caption("Click any row in the table to inspect its full text below:")
    event = st.dataframe(
        chunk_df,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="chunks_table",
    )

    selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
    if selected_rows:
        st.session_state["chunk_cursor"] = selected_rows[0]
    cursor = min(st.session_state.get("chunk_cursor", 0), len(filtered) - 1)

    nav_prev, nav_label, nav_next = st.columns([1, 3, 1])
    if nav_prev.button("◀ Previous Chunk", disabled=(cursor <= 0), width="stretch"):
        cursor = max(0, cursor - 1)
        st.session_state["chunk_cursor"] = cursor
    if nav_next.button("Next Chunk ▶", disabled=(cursor >= len(filtered) - 1), width="stretch"):
        cursor = min(len(filtered) - 1, cursor + 1)
        st.session_state["chunk_cursor"] = cursor

    selected_chunk = filtered[cursor]
    page_label = f" · Page {selected_chunk['page']}" if selected_chunk["page"] else ""
    nav_label.markdown(
        f"<div style='text-align:center;padding-top:6px;'><b>Chunk {selected_chunk['id']}</b> "
        f"({html.escape(selected_chunk['source'])}{html.escape(page_label)}) · "
        f"{selected_chunk['char_count']} chars · {selected_chunk['word_count']} words</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        overlap_prefix = ""
        if selected_chunk["id"] > 0:
            prev_chunk = chunks[selected_chunk["id"] - 1]
            if prev_chunk["source"] == selected_chunk["source"]:
                overlap_prefix = find_overlap_prefix(prev_chunk["content"], selected_chunk["content"])

        if overlap_prefix:
            rest = selected_chunk["content"][len(overlap_prefix) :]
            chunk_html = (
                f"<span style='background:rgba(255,184,115,0.22);border-bottom:2px solid #FFB873;"
                f"color:#FFB873;padding:1px 3px;border-radius:3px;' title='Overlapping context from previous chunk'>"
                f"{html.escape(overlap_prefix)}</span>{html.escape(rest)}"
            ).replace("\n", "<br>")
            overlap_note = f"Overlap tail: {len(overlap_prefix)} chars"
        else:
            chunk_html = html.escape(selected_chunk["content"]).replace("\n", "<br>")
            overlap_note = "Overlap tail: 0 chars"

        page_tag = f"Page {selected_chunk['page']}" if selected_chunk["page"] else "Text"
        st.markdown(
            f"""
            <div class="obs-chunk-card">
                <div class="obs-chunk-card-header">
                    <span>Chunk #{selected_chunk['id']:02d} · {html.escape(selected_chunk['source'])}</span>
                    <span class="obs-mono" style="color:#4CD7F6;font-size:11px;">{selected_chunk['char_count']} chars</span>
                </div>
                <div>{chunk_html}</div>
                <div class="obs-chunk-card-footer">
                    <span style="color:#FFB873;">{overlap_note}</span>
                    <span style="color:#BCC9CD;">{page_tag} · {selected_chunk['word_count']} words</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown("**Chunk Size Distribution**")
        dist_chart = (
            alt.Chart(pd.DataFrame([{"Chunk": f"#{c['id']}", "Characters": c["char_count"]} for c in filtered]))
            .mark_bar(color="#4CD7F6", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Chunk:N", sort=None),
                y=alt.Y("Characters:Q"),
                tooltip=["Chunk", "Characters"],
            )
            .properties(height=210)
        )
        st.altair_chart(style_telemetry_chart(dist_chart), width="stretch")


def render_vectors_tab(kb: dict, last_run: dict | None) -> None:
    """Render the 2D PCA vector map, cosine similarity heatmap, and nearest-neighbor inspector."""
    chunks = kb["chunks"]
    embeddings = kb["embeddings"]

    st.subheader("Behind the Scenes: Embeddings & FAISS Vector Space")
    st.markdown(
        f"- **Embedding Model**: `{EMBEDDING_MODEL_NAME}` (`{kb['dimension']}` dimensions)\n"
        f"- **Index Type**: `faiss.IndexFlatIP` (exact inner product on L2-normalized vectors = Cosine Similarity)\n"
        f"- **Stored Matrix**: `{embeddings.shape[0]} x {embeddings.shape[1]}` (`float32`)"
    )

    st.markdown("#### Interactive 2D Embedding Space Map (PCA Projection)")
    if len(chunks) >= 2:
        query_vec = last_run["query_vec"] if last_run else None
        accepted_ids = {c["id"] for c in last_run["accepted_chunks"]} if last_run else set()
        coords_2d, query_2d = project_embeddings_2d(embeddings, query_vec)

        plot_rows = [
            {
                "x": float(coords_2d[i, 0]),
                "y": float(coords_2d[i, 1]),
                "Label": f"Chunk {c['id']}",
                "Source": c["source"],
                "Role": "Retrieved Top-K" if c["id"] in accepted_ids else "Stored Chunk",
                "Snippet": format_snippet(c["content"], 100),
            }
            for i, c in enumerate(chunks)
        ]
        if query_2d is not None and last_run is not None:
            plot_rows.append(
                {
                    "x": float(query_2d[0]),
                    "y": float(query_2d[1]),
                    "Label": "Your Query",
                    "Source": "Query",
                    "Role": "Active Query",
                    "Snippet": last_run["query"],
                }
            )

        plot_df = pd.DataFrame(plot_rows)
        scatter = (
            alt.Chart(plot_df)
            .mark_point(filled=True)
            .encode(
                x=alt.X("x:Q", title="Principal Component 1"),
                y=alt.Y("y:Q", title="Principal Component 2"),
                color=alt.Color(
                    "Role:N",
                    scale=alt.Scale(
                        domain=["Active Query", "Retrieved Top-K", "Stored Chunk"],
                        range=["#FFB873", "#4CD7F6", "#386570"],
                    ),
                ),
                shape=alt.Shape("Role:N"),
                size=alt.Size(
                    "Role:N",
                    scale=alt.Scale(
                        domain=["Active Query", "Retrieved Top-K", "Stored Chunk"],
                        range=[320, 190, 100],
                    ),
                    legend=None,
                ),
                tooltip=["Label", "Source", "Role", "Snippet"],
            )
            .properties(height=340)
            .interactive()
        )
        st.altair_chart(style_telemetry_chart(scatter), width="stretch")
        if query_2d is None:
            st.caption("Tip: Run a question in **Ask & Live Pipeline** to see your Query Vector and Top-K matches highlighted here.")
    else:
        st.info("Add or split into at least 2 chunks to visualize the 2D embedding map.")

    if 2 <= len(chunks) <= 25:
        with st.expander("Chunk-to-Chunk Cosine Similarity Heatmap", expanded=False):
            sim_matrix = embeddings @ embeddings.T
            heat_rows = [
                {
                    "Chunk X": f"#{i}",
                    "Chunk Y": f"#{j}",
                    "Similarity": round(float(sim_matrix[i, j]), 4),
                }
                for i in range(len(chunks))
                for j in range(len(chunks))
            ]
            heatmap = (
                alt.Chart(pd.DataFrame(heat_rows))
                .mark_rect()
                .encode(
                    x=alt.X("Chunk X:N", sort=None),
                    y=alt.Y("Chunk Y:N", sort=None),
                    color=alt.Color("Similarity:Q", scale=alt.Scale(scheme="tealblues")),
                    tooltip=["Chunk X", "Chunk Y", alt.Tooltip("Similarity:Q", format=".4f")],
                )
                .properties(height=280)
            )
            st.altair_chart(style_telemetry_chart(heatmap), width="stretch")

    st.divider()
    col_inspect, col_neighbors = st.columns(2)

    with col_inspect:
        inspect_vec_id = st.selectbox(
            "Inspect stored vector & nearest neighbors",
            options=list(range(len(chunks))),
            format_func=lambda cid: f"Vector {cid} — {chunks[cid]['source']}",
            key="vec_inspector_select",
        )
        vec_slice = embeddings[inspect_vec_id][:32]
        st.caption(
            f"First 32 of {kb['dimension']} dimensions for Vector {inspect_vec_id} "
            f"(L2 norm = {float(np.linalg.norm(embeddings[inspect_vec_id])):.4f}):"
        )
        st.bar_chart(pd.DataFrame({"value": vec_slice}))

    with col_neighbors:
        st.markdown(f"**Nearest Neighbors in FAISS to Chunk {inspect_vec_id}**")
        k_neighbors = min(5, kb["index"].ntotal)
        dists, idxs = kb["index"].search(embeddings[inspect_vec_id : inspect_vec_id + 1], k_neighbors)
        neighbor_rows = []
        for rank, (sim, n_idx) in enumerate(zip(dists[0], idxs[0]), start=1):
            if n_idx == -1:
                continue
            n_chunk = chunks[int(n_idx)]
            neighbor_rows.append(
                {
                    "Rank": rank,
                    "Chunk ID": n_chunk["id"],
                    "Cosine Sim": round(float(sim), 4),
                    "Source": n_chunk["source"],
                    "Snippet": format_snippet(n_chunk["content"], 75),
                }
            )
        st.dataframe(pd.DataFrame(neighbor_rows), width="stretch", hide_index=True)


def _evaluate_query_strategies(
    query: str,
    kb: dict,
    candidate_k: int,
    rrf_k: int,
    eval_k: int,
) -> dict[str, list[int]]:
    """Run all four retrieval strategies on one query and return top eval_k chunk IDs."""
    pool_k = max(candidate_k, eval_k)
    vec_res, _ = vector_search(query, kb, candidate_k=pool_k)
    kw_res, _ = keyword_search(query, kb["chunks"], candidate_k=pool_k)
    rrf_res = reciprocal_rank_fusion(vec_res, kw_res, k=rrf_k)
    rerank_res = rerank_candidates(query, rrf_res[:candidate_k], top_k=eval_k)
    return {
        "Vector Search (FAISS)": [r["id"] for r in vec_res[:eval_k]],
        "Keyword Search (BM25-style)": [r["id"] for r in kw_res[:eval_k]],
        "Hybrid Search (RRF)": [r["id"] for r in rrf_res[:eval_k]],
        "Hybrid + Cross-Encoder Rerank": [r["id"] for r in rerank_res[:eval_k]],
    }


def render_evaluation_tab(kb: dict, candidate_k: int, rrf_k: int) -> None:
    """Render the retrieval benchmarking tab for single queries and multi-query suites."""
    chunks = kb["chunks"]
    st.subheader("Interactive Retrieval Evaluation Lab")
    st.write(
        "Mark ground-truth relevant chunks for a question and compare **Vector-Only**, "
        "**Keyword-Only**, **Hybrid (RRF)**, and **Hybrid + Cross-Encoder Reranking**."
    )

    eval_query = st.text_input(
        "Evaluation Question",
        value="What are the VPN and MFA requirements?"
        if st.session_state.get("loaded_source") == "sample"
        else "",
        key="eval_query_input",
    )

    relevant_selection = st.multiselect(
        "Select Ground-Truth Relevant Chunk IDs",
        options=[c["id"] for c in chunks],
        format_func=lambda cid: (
            f"Chunk {cid} ({chunks[cid]['source']}): {format_snippet(chunks[cid]['content'], 90)}"
        ),
    )

    max_k = min(10, len(chunks))
    if max_k > 1:
        eval_k = render_studio_slider("Evaluation Cutoff (K)", 1, max_k, 1, "eval_cutoff_k", default=min(3, max_k))
    else:
        eval_k = 1
        st.caption("Evaluation Cutoff (K): 1 (only 1 chunk available)")

    col_run, col_add, col_clear = st.columns(3)
    run_eval = col_run.button("Run Single Evaluation", type="primary", width="stretch")
    add_case = col_add.button("Add to Multi-Query Suite", width="stretch")
    clear_suite = col_clear.button("Clear Suite", width="stretch")

    if clear_suite:
        st.session_state["eval_suite"] = []

    if add_case:
        if not eval_query.strip() or not relevant_selection:
            st.warning("Enter a question and select at least one relevant chunk ID before adding.")
        else:
            st.session_state.setdefault("eval_suite", []).append(
                {"question": eval_query.strip(), "relevant_ids": set(relevant_selection)}
            )

    if run_eval:
        if not eval_query.strip() or not relevant_selection:
            st.warning("Please enter an evaluation question and select at least one relevant chunk ID.")
        else:
            relevant_set = set(relevant_selection)
            strategies = _evaluate_query_strategies(eval_query, kb, candidate_k, rrf_k, eval_k)

            eval_rows = [
                {
                    "Strategy": name,
                    "Retrieved IDs": str(ids),
                    f"Precision@{eval_k}": round(precision_at_k(ids, relevant_set, eval_k), 3),
                    f"Recall@{eval_k}": round(recall_at_k(ids, relevant_set, eval_k), 3),
                    "Reciprocal Rank (RR)": round(reciprocal_rank(ids, relevant_set), 3),
                    "Average Precision (AP)": round(average_precision(ids, relevant_set), 3),
                }
                for name, ids in strategies.items()
            ]
            eval_df = pd.DataFrame(eval_rows)
            best_row = max(eval_rows, key=lambda r: (r["Average Precision (AP)"], r[f"Precision@{eval_k}"]))
            ek1, ek2, ek3, ek4 = st.columns(4)
            ek1.metric("Top Strategy", best_row["Strategy"])
            ek2.metric(f"Best Precision@{eval_k}", best_row[f"Precision@{eval_k}"])
            ek3.metric(f"Best Recall@{eval_k}", best_row[f"Recall@{eval_k}"])
            ek4.metric("Best AP", best_row["Average Precision (AP)"])
            st.dataframe(eval_df, width="stretch", hide_index=True)

            melted = eval_df.melt(
                id_vars=["Strategy"],
                value_vars=[
                    f"Precision@{eval_k}",
                    f"Recall@{eval_k}",
                    "Reciprocal Rank (RR)",
                    "Average Precision (AP)",
                ],
                var_name="Metric",
                value_name="Score",
            )
            chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Strategy:N", sort=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(range=["#4CD7F6", "#10B981", "#FFB873", "#A1CEDB"]),
                    ),
                    xOffset="Metric:N",
                    tooltip=["Strategy", "Metric", "Score"],
                )
                .properties(height=300)
            )
            st.altair_chart(style_telemetry_chart(chart), width="stretch")

    suite = st.session_state.get("eval_suite", [])
    if suite:
        st.divider()
        st.markdown(f"#### Multi-Query Benchmark Suite ({len(suite)} test cases)")
        for idx, tc in enumerate(suite, start=1):
            st.write(f"{idx}. **{tc['question']}** — Relevant IDs: `{sorted(tc['relevant_ids'])}`")

        if st.button("Run Full Suite (MRR & MAP)", type="primary"):
            agg: dict[str, dict[str, list[float]]] = {}

            for tc in suite:
                rel = tc["relevant_ids"]
                runs = _evaluate_query_strategies(tc["question"], kb, candidate_k, rrf_k, eval_k)
                for name, ids in runs.items():
                    bucket = agg.setdefault(name, {"p": [], "r": [], "rr": [], "ap": []})
                    bucket["p"].append(precision_at_k(ids, rel, eval_k))
                    bucket["r"].append(recall_at_k(ids, rel, eval_k))
                    bucket["rr"].append(reciprocal_rank(ids, rel))
                    bucket["ap"].append(average_precision(ids, rel))

            summary_rows = [
                {
                    "Strategy": name,
                    f"Avg Precision@{eval_k}": round(sum(vals["p"]) / len(vals["p"]), 3),
                    f"Avg Recall@{eval_k}": round(sum(vals["r"]) / len(vals["r"]), 3),
                    "MRR": round(sum(vals["rr"]) / len(vals["rr"]), 3),
                    "MAP": round(sum(vals["ap"]) / len(vals["ap"]), 3),
                }
                for name, vals in agg.items()
            ]
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Welcome Landing Page & Application Entrypoint
# ---------------------------------------------------------------------------


def _reset_sidebar_config() -> None:
    """Reset sidebar chunking and retrieval parameters to defaults."""
    st.session_state.update(DEFAULT_SIDEBAR_CONFIG)


def render_welcome_screen(
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    rrf_k: int,
) -> bool:
    """Render the Obsidian Telemetry landing experience matching the studio design."""
    landing_tabs = ["Overview", "Chunk Inspector", "2D Vector Map", "Benchmarks"]
    try_sample, active_tab = render_hero_box(
        indexed=False,
        tab_options=landing_tabs,
        nav_key="landing_nav_tab",
    )

    overlap_px = max(10, min(52, round((chunk_overlap / max(1, chunk_size)) * 180)))

    if active_tab == "Overview":
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="obs-bento">
                    <div>
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                            <div class="obs-bento-title" style="margin:0;">1. Upload Any Document</div>
                            <span class="obs-icon">description</span>
                        </div>
                        <div class="obs-bento-desc">Drop PDF, TXT, MD, CSV, or JSON files in the sidebar. Pages are parsed and split into overlapping chunks.</div>
                    </div>
                    <div class="obs-micro-box">
                        <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                            <span style="color:#BCC9CD;">WINDOW PREVIEW</span>
                            <span style="color:#4CD7F6;">{chunk_size}c / {chunk_overlap}ov</span>
                        </div>
                        <div style="display:flex;gap:4px;height:10px;">
                            <div style="flex:1;background:#1E4D58;border:1px solid #4CD7F6;border-radius:3px;"></div>
                            <div style="width:{overlap_px}px;background:#E89337;border-radius:3px;"></div>
                            <div style="flex:1;background:#1E4D58;border:1px solid #4CD7F6;border-radius:3px;"></div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="obs-bento">
                    <div>
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                            <div class="obs-bento-title" style="margin:0;">2. Inspect Vectors &amp; Hybrid Search</div>
                            <span class="obs-icon">scatter_plot</span>
                        </div>
                        <div class="obs-bento-desc">Explore the 2D FAISS vector map, BM25 keyword scores, Reciprocal Rank Fusion, and Cross-Encoder reranking.</div>
                    </div>
                    <div class="obs-micro-box" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
                        <span style="background:#1B2122;padding:2px 6px;border-radius:4px;">FAISS</span>
                        <span style="color:#869397;">+</span>
                        <span style="background:#1B2122;padding:2px 6px;border-radius:4px;">BM25</span>
                        <span style="color:#869397;">→</span>
                        <span style="background:#1E4D58;color:#4CD7F6;padding:2px 6px;border-radius:4px;">RRF k={rrf_k}</span>
                        <span style="color:#869397;">→</span>
                        <span style="background:#252B2D;color:#FFB873;padding:2px 6px;border-radius:4px;">Top-{top_k}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="obs-bento">
                    <div>
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                            <div class="obs-bento-title" style="margin:0;">3. Evaluate Retrieval Quality</div>
                            <span class="obs-icon">analytics</span>
                        </div>
                        <div class="obs-bento-desc">Benchmark Precision@K, Recall@K, RR/MRR, and AP/MAP across retrieval strategies.</div>
                    </div>
                    <div class="obs-micro-box" style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">
                        <span>Precision@K</span>
                        <span>Recall@K</span>
                        <span>RR / MRR</span>
                        <span>AP / MAP</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    elif active_tab == "Chunk Inspector":
        st.markdown(
            """
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:12px;">
                <div>
                    <h3 style="margin:0;font-family:'Alatsi',sans-serif;font-weight:400;">Chunk Inspector</h3>
                    <div style="font-size:13px;color:#BCC9CD;">Inspect overlapping token windows and metadata from indexed documents.</div>
                </div>
                <span class="obs-pill-primary" style="border-radius:8px;">Sample Policy Corpus · 3 Chunks Shown</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p1, p2 = st.columns(2)
        p1.markdown(
            """
            <div class="obs-chunk-card">
                <div class="obs-chunk-card-header">
                    <span>Chunk #01 · Remote_Work_Policy_2026.pdf</span>
                    <span class="obs-mono" style="color:#4CD7F6;font-size:11px;">492 chars</span>
                </div>
                <div style="color:#BCC9CD;">Full-time employees may work remotely up to three days per week following manager approval. Core collaboration hours remain 10:00 to 15:00 local time.</div>
                <div class="obs-chunk-card-footer">
                    <span style="color:#FFB873;">Overlap tail: 50 chars</span>
                    <span style="color:#BCC9CD;">Page 2</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p2.markdown(
            """
            <div class="obs-chunk-card">
                <div class="obs-chunk-card-header">
                    <span>Chunk #02 · Data_Security_Standard.md</span>
                    <span class="obs-mono" style="color:#4CD7F6;font-size:11px;">488 chars</span>
                </div>
                <div style="color:#BCC9CD;">All customer PII must be encrypted at rest using AES-256-GCM and transmitted exclusively over TLS 1.3. Hardware security keys are mandatory for production access.</div>
                <div class="obs-chunk-card-footer">
                    <span style="color:#FFB873;">Overlap tail: 50 chars</span>
                    <span style="color:#BCC9CD;">Section 4.1</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif active_tab == "2D Vector Map":
        st.markdown(
            """
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:12px;">
                <div>
                    <h3 style="margin:0;font-family:'Alatsi',sans-serif;font-weight:400;">2D FAISS Vector Space &amp; Hybrid Trace</h3>
                    <div style="font-size:13px;color:#BCC9CD;">PCA projection of document chunks relative to the active evaluation query.</div>
                </div>
                <span class="obs-pill-primary" style="border-radius:8px;">Query: &quot;encryption requirements for remote laptops&quot;</span>
            </div>
            <div style="background:#090F11;border:1px solid #3D494C;border-radius:12px;padding:16px;">
              <svg viewBox="0 0 640 220" style="width:100%;height:220px;background:#171D1E;border:1px solid #3D494C;border-radius:8px;">
                <line x1="0" y1="55" x2="640" y2="55" stroke="#252B2D" stroke-width="1"></line>
                <line x1="0" y1="110" x2="640" y2="110" stroke="#252B2D" stroke-width="1"></line>
                <line x1="0" y1="165" x2="640" y2="165" stroke="#252B2D" stroke-width="1"></line>
                <line x1="160" y1="0" x2="160" y2="220" stroke="#252B2D" stroke-width="1"></line>
                <line x1="320" y1="0" x2="320" y2="220" stroke="#252B2D" stroke-width="1"></line>
                <line x1="480" y1="0" x2="480" y2="220" stroke="#252B2D" stroke-width="1"></line>
                <circle cx="140" cy="68" r="5" fill="#386570"></circle>
                <circle cx="195" cy="92" r="5" fill="#386570"></circle>
                <circle cx="485" cy="145" r="5" fill="#386570"></circle>
                <circle cx="520" cy="128" r="5" fill="#386570"></circle>
                <line x1="320" y1="110" x2="275" y2="82" stroke="#4CD7F6" stroke-width="1.5" stroke-dasharray="4 3"></line>
                <line x1="320" y1="110" x2="368" y2="88" stroke="#4CD7F6" stroke-width="1.5" stroke-dasharray="4 3"></line>
                <line x1="320" y1="110" x2="340" y2="152" stroke="#4CD7F6" stroke-width="1.5" stroke-dasharray="4 3"></line>
                <circle cx="275" cy="82" r="7" fill="#4CD7F6"></circle>
                <circle cx="368" cy="88" r="7" fill="#4CD7F6"></circle>
                <circle cx="340" cy="152" r="7" fill="#4CD7F6"></circle>
                <circle cx="320" cy="110" r="9" fill="#FFB873" stroke="#090F11" stroke-width="2"></circle>
                <text x="334" y="114" fill="#FFB873" font-size="11" font-family="Spline Sans Mono">Query</text>
              </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif active_tab == "Benchmarks":
        st.markdown(
            """
            <div style="margin-bottom:12px;">
                <h3 style="margin:0;font-family:'Alatsi',sans-serif;font-weight:400;">Retrieval Quality Benchmarks</h3>
                <div style="font-size:13px;color:#BCC9CD;">Comparative evaluation across Dense FAISS, Sparse BM25, RRF Fusion, and Cross-Encoder Reranking.</div>
            </div>
            <table class="obs-bench-table">
                <thead>
                    <tr>
                        <th>Strategy</th>
                        <th>Precision@3</th>
                        <th>Recall@3</th>
                        <th>MRR</th>
                        <th>MAP</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="strategy-cell">BM25 Keyword Only</td>
                        <td>0.67</td>
                        <td>0.61</td>
                        <td>0.72</td>
                        <td>0.65</td>
                    </tr>
                    <tr>
                        <td class="strategy-cell">FAISS Dense Only</td>
                        <td>0.78</td>
                        <td>0.74</td>
                        <td>0.81</td>
                        <td>0.76</td>
                    </tr>
                    <tr class="highlight-row">
                        <td class="strategy-cell">Hybrid RRF + Cross-Encoder</td>
                        <td>0.92</td>
                        <td>0.89</td>
                        <td>0.94</td>
                        <td>0.90</td>
                    </tr>
                </tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )

    return try_sample


def main() -> None:
    """Configure the Streamlit app, render sidebar controls, index corpus, and route tabs."""
    st.set_page_config(
        page_title="RAG Pipeline Explorer & Evaluator",
        page_icon="🔍",
        layout="wide",
    )

    inject_custom_css()

    for key, val in DEFAULT_SIDEBAR_CONFIG.items():
        st.session_state.setdefault(key, val)

    with st.sidebar:
        sidebar_brand_slot = st.empty()

        st.markdown(
            """
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span style="font-size:15px;font-weight:600;color:#DEE3E6;">1. Upload Documents</span>
                <span class="obs-mono" style="font-size:11px;color:#BCC9CD;">MAX 200MB</span>
            </div>
            <p style="font-size:13px;color:#BCC9CD;margin:0 0 10px 0;line-height:1.45;">
                Upload PDF (text or scanned), TXT, MD, CSV, JSON, or Image files
            </p>
            """,
            unsafe_allow_html=True,
        )
        uploaded_files = st.file_uploader(
            "Upload PDF (text or scanned), TXT, MD, CSV, JSON, or Image files",
            type=SUPPORTED_EXTENSIONS,
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        col_s, col_rst = st.columns(2)
        with col_s:
            use_sample_docs = st.button("Load Sample", icon=":material/auto_awesome:", key="btn_sample", width="stretch")
        with col_rst:
            if st.button("Clear History", icon=":material/delete_sweep:", width="stretch"):
                st.session_state["last_run"] = None
                st.session_state["qa_history"] = []
                st.session_state["last_clicked_pill"] = None

        st.divider()
        cfg_head_l, cfg_head_r = st.columns([5.2, 1], vertical_alignment="center")
        cfg_head_l.markdown(
            "<span style='font-size:14px;font-weight:600;color:#DEE3E6;white-space:nowrap;'>2. Chunking &amp; Retrieval Config</span>",
            unsafe_allow_html=True,
        )
        with cfg_head_r:
            st.button(
                "",
                icon=":material/restart_alt:",
                help="Reset parameters to defaults",
                on_click=_reset_sidebar_config,
                key="btn_reset",
            )

        chunk_size = render_studio_slider("Chunk Size (chars)", 100, 2000, 50, "cfg_chunk_size")
        chunk_overlap = render_studio_slider("Chunk Overlap (chars)", 0, 400, 10, "cfg_chunk_overlap")
        candidate_k = render_studio_slider("Candidate Pool (per retriever)", 2, 25, 1, "cfg_candidate_k")
        top_k = render_studio_slider("Final Top-K Chunks", 1, 10, 1, "cfg_top_k")
        rrf_k = render_studio_slider("RRF Constant (k)", 10, 120, 5, "cfg_rrf_k")

        with st.expander("Advanced Retrieval Options", expanded=False):
            similarity_threshold = render_studio_slider("Min Vector Similarity (filter)", 0.0, 0.9, 0.05, "cfg_similarity_threshold", fmt="{:.2f}")
            use_reranker = st.checkbox("Enable Cross-Encoder Reranking", key="cfg_use_reranker")

        st.divider()
        sidebar_footer_slot = st.empty()

    def _update_sidebar_chrome(indexed: bool, doc_count: int = 0, chunk_count: int = 0) -> None:
        """Update the sidebar status badge and indexed document/chunk counter."""
        badge_cls = "obs-status-badge indexed" if indexed else "obs-status-badge"
        badge_label = "INDEXED" if indexed else "IDLE"
        sidebar_brand_slot.markdown(
            f"""
            <div class="obs-sidebar-brand">
                <div style="display:flex;align-items:center;gap:10px;">
                    <div class="obs-brand-icon"><span class="obs-icon" style="font-size:18px;">hub</span></div>
                    <div>
                        <div style="font-weight:600;font-size:13px;color:#DEE3E6;">RAG Studio</div>
                        <div class="obs-mono" style="font-size:11px;color:#BCC9CD;">FAISS · BM25 · RRF</div>
                    </div>
                </div>
                <span class="{badge_cls}">{badge_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sidebar_footer_slot.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:12px;color:#BCC9CD;">Indexed Corpus</span>
                <span class="obs-mono" style="font-size:11px;color:#DEE3E6;">{doc_count} docs · {chunk_count} chunks</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if chunk_overlap >= chunk_size:
        _update_sidebar_chrome(indexed=False)
        st.sidebar.error("Chunk overlap must be smaller than chunk size.")
        st.stop()

    raw_docs: list[dict] = []
    ocr_notices: list[str] = []
    upload_errors: list[str] = []

    if uploaded_files:
        ocr_cache = st.session_state.setdefault("ocr_cache", {})
        for file in uploaded_files:
            raw_bytes = file.getvalue()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            cache_key = (file.name, file_hash)

            if cache_key in ocr_cache:
                pages, used_ocr = ocr_cache[cache_key]
                err = None
            else:
                with st.spinner(f"Extracting text from {file.name}..."):
                    pages, err, used_ocr = extract_document_pages(file.name, raw_bytes)
                if pages:
                    ocr_cache[cache_key] = (pages, used_ocr)

            if err:
                upload_errors.append(f"{file.name}: {err}")
            elif not pages:
                upload_errors.append(f"{file.name}: No readable text could be extracted.")
            else:
                raw_docs.extend(pages)
                if used_ocr:
                    ocr_notices.append(f"{file.name} ({len(pages)} scanned page(s) extracted via Gemini Vision OCR)")

        st.session_state["loaded_source"] = "uploaded"
    elif use_sample_docs or st.session_state.get("loaded_source") == "sample":
        if SAMPLE_DOCS_DIR.exists():
            for path in sorted(SAMPLE_DOCS_DIR.glob("*.txt")):
                pages, _, _ = extract_document_pages(path.name, path.read_bytes(), allow_ocr=False)
                raw_docs.extend(pages)
            st.session_state["loaded_source"] = "sample"

    for msg in upload_errors:
        st.error(msg)

    for notice in ocr_notices:
        st.info(f"Scanned PDF/Image OCR enabled: {notice}")

    if not raw_docs:
        _update_sidebar_chrome(indexed=False)
        render_telemetry_topbar(chunk_size, chunk_overlap, top_k, rrf_k)
        if uploaded_files:
            return
        if render_welcome_screen(chunk_size, chunk_overlap, top_k, rrf_k) and SAMPLE_DOCS_DIR.exists():
            st.session_state["loaded_source"] = "sample"
            st.rerun()
        return

    doc_signature = hashlib.sha256(
        "\0".join(f"{d['source']}|{d['page']}|{d['text']}" for d in raw_docs).encode("utf-8")
    ).hexdigest()
    kb_key = (doc_signature, chunk_size, chunk_overlap)

    if st.session_state.get("kb_key") == kb_key and "kb_data" in st.session_state:
        kb = st.session_state["kb_data"]
    else:
        try:
            kb = build_knowledge_base(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        except ValueError as err:
            _update_sidebar_chrome(indexed=False)
            st.error(str(err))
            return
        st.session_state["kb_key"] = kb_key
        st.session_state["kb_data"] = kb
        st.session_state["last_run"] = None
        st.session_state["qa_history"] = []
        st.session_state["eval_suite"] = []
        st.session_state["last_clicked_pill"] = None
        st.session_state["chunk_cursor"] = 0

    chunks = kb["chunks"]
    unique_sources = sorted({c["source"] for c in chunks})
    avg_chars = round(sum(c["char_count"] for c in chunks) / len(chunks))

    _update_sidebar_chrome(indexed=True, doc_count=len(unique_sources), chunk_count=len(chunks))
    render_telemetry_topbar(chunk_size, chunk_overlap, top_k, rrf_k)

    indexed_tabs = ["Ask & Live Pipeline", "Chunk Inspector", "2D Vector Map", "Benchmarks"]
    _, active_view = render_hero_box(
        indexed=True,
        tab_options=indexed_tabs,
        nav_key="indexed_nav_tab",
        doc_count=len(unique_sources),
        chunk_count=len(chunks),
        avg_chars=avg_chars,
        dimension=kb["dimension"],
    )
    render_pipeline_banner(kb, st.session_state.get("last_run"))

    if active_view == "Ask & Live Pipeline":
        render_ask_tab(kb, candidate_k, top_k, rrf_k, similarity_threshold, use_reranker)
    elif active_view == "Chunk Inspector":
        render_chunks_tab(kb, chunk_size, chunk_overlap)
    elif active_view == "2D Vector Map":
        render_vectors_tab(kb, st.session_state.get("last_run"))
    elif active_view == "Benchmarks":
        render_evaluation_tab(kb, candidate_k, rrf_k)


if __name__ == "__main__":
    main()
