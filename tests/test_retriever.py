import math
import sys
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import retriever
from shared.schema import Chunk, IndexNotReadyError


def chunk(key, **kwargs):
    return Chunk(key, f"text for {key}", **kwargs)


class Search:
    def __init__(self, results=(), *, barrier=None):
        self.results = list(results)
        self.barrier = barrier
        self.calls = []

    def search(self, query, limit):
        self.calls.append((query, limit))
        if self.barrier:
            self.barrier.wait(timeout=5)
        return self.results


class Reranker:
    def __init__(self, scores=None):
        self.scores = scores
        self.batches = []

    def score(self, pairs):
        self.batches.append(list(pairs))
        return [1.0] * len(pairs) if self.scores is None else self.scores


class RetrieverTests(unittest.TestCase):
    def make_retriever(self, dense, sparse, reranker, **kwargs):
        return retriever.Retriever(dense, sparse, reranker, **kwargs)

    def test_parallel_search_and_normalized_query(self):
        both_started = Barrier(2)
        dense, sparse = Search([chunk("x")], barrier=both_started), Search(barrier=both_started)
        rerank = Reranker()
        result = self.make_retriever(dense, sparse, rerank).retrieve("  HP  ")
        self.assertEqual([hit.chunk.chunk_id for hit in result], ["x"])
        self.assertEqual(dense.calls, [("học phí", 20)])
        self.assertEqual(sparse.calls, dense.calls)
        self.assertEqual(rerank.batches, [[("học phí", "text for x")]])

    def test_rrf_first_duplicate_counts_and_missing_branch_adds_zero(self):
        x, y, z = map(chunk, "xyz")
        search = self.make_retriever(Search([x, x, y]), Search([y, z]), Reranker())
        result = search.retrieve("quy chế")
        self.assertEqual([hit.chunk.chunk_id for hit in result], ["y", "x", "z"])
        for hit, expected in zip(result, (1/63 + 1/61, 1/61, 1/62)):
            self.assertAlmostEqual(hit.rrf_score, expected)

    def test_ties_are_deterministic_and_recency_is_time_gated(self):
        old = chunk("a", published_date="2026-06-03")
        latest = chunk("z", published_date="2026-11-30")
        rerank = Reranker()
        search = self.make_retriever(Search([old]), Search([latest]), rerank, today=lambda: date(2026, 11, 30))
        for query in ("quy định", "mã a2026b"):
            normal = search.retrieve(query)
            self.assertEqual([hit.chunk.chunk_id for hit in normal], ["a", "z"])
            self.assertEqual([hit.recency_boost for hit in normal], [0, 0])
        for query in ("mới nhất", "hiện tại", "năm nay", "học kỳ này", "năm 2026"):
            timed = search.retrieve(query)
            self.assertEqual([hit.chunk.chunk_id for hit in timed], ["z", "a"])
            self.assertAlmostEqual(timed[0].recency_boost, 0.0002)
            self.assertAlmostEqual(timed[1].recency_boost, 0.0001)

    def test_superseded_excluded_and_unusable_dates_get_no_boost(self):
        x = chunk("x", status=" SUPERSEDED ")
        y = chunk("y", published_date="not-a-date")
        z = chunk("z", published_date="2026-12-31")
        rerank = Reranker()
        result = self.make_retriever(Search([x, y, z]), Search([chunk("x")]), rerank,
                                     today=lambda: date(2026, 12, 30)).retrieve("mới nhất")
        self.assertEqual([hit.chunk.chunk_id for hit in result], ["y", "z"])
        self.assertEqual([hit.recency_boost for hit in result], [0, 0])
        self.assertEqual(len(rerank.batches[0]), 2)

    def test_reranks_one_batch_of_20_then_returns_best_5(self):
        dense = [chunk(f"d{i:02}") for i in range(21)]
        sparse = [chunk(f"s{i:02}") for i in range(21)]
        rerank = Reranker(list(range(20)))
        result = self.make_retriever(Search(dense), Search(sparse), rerank).retrieve("học phí")
        self.assertEqual(len(rerank.batches), 1)
        self.assertEqual(len(rerank.batches[0]), 20)
        self.assertEqual([hit.chunk.chunk_id for hit in result], ["s09", "d09", "s08", "d08", "s07"])
        self.assertEqual([hit.rerank_score for hit in result], [19, 18, 17, 16, 15])

    def test_threshold_is_strict_and_only_finite_scores_qualify(self):
        rerank = Reranker([0.2, 0.1, math.nan, math.inf, -math.inf])
        search = self.make_retriever(Search(list(map(chunk, "abcde"))), Search(), rerank, min_score=0.1)
        self.assertEqual([hit.chunk.chunk_id for hit in search.retrieve("abc")], ["a"])
        rerank.scores[0] = 0.1
        self.assertEqual(search.retrieve("abc"), [])

    def test_empty_query_and_no_candidates_bypass_later_stages(self):
        dense, sparse, rerank = Search(), Search(), Reranker()
        search = self.make_retriever(dense, sparse, rerank)
        self.assertEqual(search.retrieve("  \t"), [])
        self.assertEqual(dense.calls, [])
        self.assertEqual(sparse.calls, [])
        self.assertEqual(search.retrieve("quy định"), [])
        self.assertEqual(rerank.batches, [])

    def test_score_count_mismatch_fails_loudly(self):
        search = self.make_retriever(Search([chunk("x")]), Search(), Reranker([]))
        with self.assertRaisesRegex(ValueError, "score"):
            search.retrieve("quy chế")

    def test_missing_index_is_not_an_empty_result(self):
        with TemporaryDirectory() as tmp:
            index = Path(tmp) / "missing"
            with self.assertRaises(IndexNotReadyError):
                retriever.Retriever.from_chroma(lambda _: [0.0], path=index)
            self.assertFalse(index.exists())

    def test_from_chroma_shares_snapshot_ids_between_branches(self):
        source = {"source_url": "https://example.test/fee", "status": "current"}
        collection = Mock()
        collection.count.return_value = 2
        collection.get.return_value = {
            "ids": ["fee", "other"], "documents": ["học phí", "lịch thi"],
            "metadatas": [source, None],
        }
        collection.query.return_value = {
            "ids": [["other", "fee"]], "documents": [["lịch thi", "học phí"]],
            "metadatas": [[None, source]],
        }
        rank_bm25 = SimpleNamespace(BM25Okapi=Mock(return_value=Mock(get_scores=lambda _: [1.0, 0.0])))
        rerank = Reranker([2.0, -1.0])
        with (
            patch.dict(sys.modules, {"rank_bm25": rank_bm25}),
            patch("app.retrieval_backends.open_collection", return_value=collection),
            patch("app.retrieval_backends.BGEReranker", return_value=rerank),
        ):
            embed_query = Mock(return_value=[0.25, 0.75])
            search = retriever.Retriever.from_chroma(embed_query)
            hits = search.retrieve("HP")
        self.assertEqual(rerank.batches, [[("học phí", "học phí"), ("học phí", "lịch thi")]])
        self.assertEqual([hit.chunk.chunk_id for hit in hits], ["fee"])
        self.assertEqual(hits[0].chunk.metadata["source_url"], source["source_url"])
        self.assertAlmostEqual(hits[0].rrf_score, 1/61 + 1/62)
        embed_query.assert_called_once_with("học phí")
