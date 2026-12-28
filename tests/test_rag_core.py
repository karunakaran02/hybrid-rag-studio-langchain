"""Offline unit tests for core chunking, keyword retrieval, RRF fusion, and metrics."""

import unittest

from langchain_huggingface.app import (
    average_precision,
    chunk_text,
    find_overlap_prefix,
    keyword_search,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    reciprocal_rank_fusion,
    tokenize,
)
from langchain_huggingface.rag.rag_faiss import split_text


class TestChunkingAndHelpers(unittest.TestCase):
    def test_chunk_text_empty_and_short(self) -> None:
        self.assertEqual(chunk_text("   \n\n  ", chunk_size=100, chunk_overlap=20), [])
        self.assertEqual(chunk_text("Short text", chunk_size=100, chunk_overlap=20), ["Short text"])

    def test_chunk_text_creates_overlapping_chunks(self) -> None:
        text = " ".join(f"word{i}" for i in range(60))
        chunks = chunk_text(text, chunk_size=80, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)
        overlap = find_overlap_prefix(chunks[0], chunks[1], min_len=4)
        self.assertTrue(len(overlap) > 0)

    def test_split_text_validation(self) -> None:
        with self.assertRaises(ValueError):
            split_text("hello world", chunk_size=0)


class TestRetrievalAndMetrics(unittest.TestCase):
    def test_tokenize_removes_stopwords(self) -> None:
        tokens = tokenize("What are the VPN and MFA requirements?")
        self.assertEqual(tokens, ["vpn", "mfa", "requirements"])

    def test_keyword_search_ranks_matching_chunk_first(self) -> None:
        chunks = [
            {"id": 0, "source": "a.txt", "page": 1, "content": "Annual leave policy allows 20 days."},
            {"id": 1, "source": "b.txt", "page": 1, "content": "Always connect via company VPN and enable MFA."},
        ]
        results, tokens = keyword_search("VPN and MFA", chunks, candidate_k=5)
        self.assertEqual(tokens, ["vpn", "mfa"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], 1)
        self.assertEqual(results[0]["matched_terms"], "mfa, vpn")

    def test_reciprocal_rank_fusion_combines_scores_and_preserves_char_count(self) -> None:
        vec = [
            {"id": 0, "source": "a.txt", "page": 1, "content": "alpha text", "similarity": 0.9},
            {"id": 1, "source": "b.txt", "page": 1, "content": "beta text", "similarity": 0.7},
        ]
        kw = [
            {"id": 1, "source": "b.txt", "page": 1, "content": "beta text", "keyword_score": 2.5, "matched_terms": "beta"},
            {"id": 2, "source": "c.txt", "page": 1, "content": "gamma text", "keyword_score": 1.2, "matched_terms": "gamma"},
        ]
        fused = reciprocal_rank_fusion(vec, kw, k=60)
        self.assertEqual([item["id"] for item in fused], [1, 0, 2])
        self.assertEqual(fused[0]["char_count"], len("beta text"))
        self.assertEqual(fused[0]["vector_rank"], 2)
        self.assertEqual(fused[0]["keyword_rank"], 1)

    def test_evaluation_metrics(self) -> None:
        retrieved = [5, 2, 8, 1]
        relevant = {2, 8}
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, k=3), 2 / 3)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, k=2), 0.5)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant), 0.5)
        self.assertAlmostEqual(average_precision(retrieved, relevant), (0.5 + 2 / 3) / 2)
        self.assertEqual(precision_at_k([], relevant, k=3), 0.0)
        self.assertEqual(recall_at_k(retrieved, set(), k=3), 0.0)


if __name__ == "__main__":
    unittest.main()
