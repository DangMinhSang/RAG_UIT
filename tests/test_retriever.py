import math
import runpy
import sys
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import retriever
from app.multi_year import RetrievalPlan, YearQuery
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


class QuerySearch(Search):
    """Return results keyed by normalized query; falls back to ``results``."""

    def __init__(self, by_query=None, results=(), *, barrier=None):
        super().__init__(results, barrier=barrier)
        self.by_query = dict(by_query or {})

    def search(self, query, limit):
        self.calls.append((query, limit))
        if self.barrier:
            self.barrier.wait(timeout=5)
        return self.by_query.get(query, self.results)


class TextReranker:
    def __init__(self, scores=None):
        self.scores = dict(scores or {})
        self.batches = []

    def score(self, pairs):
        self.batches.append(list(pairs))
        return [self.scores.get(text, 1.0) for _, text in pairs]


def make_plan(query, years=(), *, comparison=False, statuses=None, subqueries=None):
    if statuses is None:
        statuses = ("active", "archived") if years or comparison else ("active",)
    if subqueries is None:
        subqueries = tuple(YearQuery(year, query) for year in years)
    return RetrievalPlan(query, tuple(years), comparison, tuple(statuses), tuple(subqueries))


class LegacySchemaFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        legacy_schema = SimpleNamespace(Chunk=Chunk, IndexNotReadyError=IndexNotReadyError)
        with patch.dict(sys.modules, {"shared.schema": legacy_schema}):
            cls.fallback = runpy.run_path(retriever.__file__)

    def test_effective_year_requires_ascii_digits_and_valid_range(self):
        effective_year = self.fallback["chunk_effective_year"]
        for value, expected in ((" 2024\t", 2024), (" 002024 ", 2024), (1900, 1900), (2099, 2099),
                                ("２０２４", None), ("202²", None), (True, None), ("1" * 5000, None),
                                ("1899", None), (2100, None), (2024.0, None)):
            with self.subTest(value=value):
                self.assertEqual(effective_year(chunk("x", metadata={"effective_year": value})), expected)
        self.assertIsNone(effective_year(chunk("x", published_date="2024-01-01")))

    def test_metadata_status_overrides_empty_or_default_status(self):
        status = self.fallback["chunk_status"]
        self.assertEqual(status(chunk("x", metadata={"status": " Archived "})), "archived")
        self.assertEqual(status(chunk("x", status="", metadata={"status": " Current "})), "active")
        self.assertEqual(status(chunk("x", status="superseded", metadata={"status": "active"})), "superseded")
        self.assertEqual(status(chunk("x", status="current", metadata={"status": "archived"})), "archived")
        self.assertEqual(status(chunk("x", status="archived", metadata={"status": "superseded"})), "superseded")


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
        old = chunk("a", published_date="2026-06-03", metadata={"effective_year": 2026})
        latest = chunk("z", published_date="2026-11-30", metadata={"effective_year": 2026})
        rerank = Reranker()
        search = self.make_retriever(Search([old]), Search([latest]), rerank, today=lambda: date(2026, 11, 30))
        for query in ("quy định", "mã a2026b", "gpa 2026.5"):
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
        with self.assertRaisesRegex(ValueError, "^reranker must return one score per candidate$"):
            search.retrieve("quy chế")

    def test_reranker_runtime_failure_is_index_not_ready(self):
        error = RuntimeError("model failed")
        rerank = Mock(spec=retriever.Reranker)
        rerank.score.side_effect = error
        search = self.make_retriever(Search([chunk("x")]), Search(), rerank)
        with self.assertRaises(IndexNotReadyError) as raised:
            search.retrieve("quy chế")
        self.assertIs(raised.exception.__cause__, error)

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

    def test_normal_question_only_allows_active_and_legacy_current(self):
        chunks = [
            chunk("active", status="active"), chunk("current", status=" current "),
            chunk("archived", status="archived"), chunk("superseded", status="superseded"),
            chunk("unknown", status="unknown"), chunk("empty", status=""),
        ]
        dense, sparse, rerank = Search(chunks), Search(), Reranker()
        search = self.make_retriever(dense, sparse, rerank)
        self.assertEqual({hit.chunk.chunk_id for hit in search.retrieve("học phí")},
                         {"active", "current", "empty"})
        self.assertEqual(len(rerank.batches[0]), 3)

    def test_year_question_unlocks_archived_but_never_superseded(self):
        chunks = [
            chunk("a", status="active", metadata={"effective_year": 2025}),
            chunk("r", status="archived", metadata={"effective_year": 2025}),
            chunk("s", status="superseded", metadata={"effective_year": 2025}),
            chunk("u", status="unknown", metadata={"effective_year": 2025}),
        ]
        search = self.make_retriever(Search(chunks), Search(), Reranker())
        self.assertEqual({hit.chunk.chunk_id for hit in search.retrieve("năm 2025")}, {"a", "r"})

    def test_comparison_without_years_unlocks_archived(self):
        chunks = [chunk("a", status="active"), chunk("r", status="archived"),
                  chunk("s", status="superseded")]
        search = self.make_retriever(Search(chunks), Search(), Reranker())
        self.assertEqual({hit.chunk.chunk_id for hit in search.retrieve("so sánh quy chế")}, {"a", "r"})

    def test_flat_year_retrieval_splits_queries_and_enforces_effective_year(self):
        a, r = chunk("a", status="archived", metadata={"effective_year": 2024}), \
            chunk("r", status="active", metadata={"effective_year": 2025})
        y2024 = make_plan("năm 2024 và 2025", (2024, 2025),
                          subqueries=(YearQuery(2024, "học phí 2024"), YearQuery(2025, "học phí 2025")))
        undated = chunk("undated", published_date="2024-01-01")
        dense = QuerySearch({"học phí 2024": [undated, r, a], "học phí 2025": [a, undated, r]})
        rerank = Reranker()
        search = self.make_retriever(dense, QuerySearch(), rerank)
        with patch.object(retriever, "plan_retrieval", return_value=y2024):
            result = search.retrieve("năm 2024 và 2025")
        self.assertEqual([hit.chunk.chunk_id for hit in result], ["a", "r"])
        self.assertEqual([call[0] for call in dense.calls], ["học phí 2024", "học phí 2025"])
        self.assertEqual(len(rerank.batches), 2)

    def test_single_year_retrieval_returns_five_exact_year_hits(self):
        candidates = [chunk("missing"), chunk("wrong", metadata={"effective_year": 2025})]
        candidates.extend(chunk(f"hit{i}", metadata={"effective_year": 2026}) for i in range(6))
        search = self.make_retriever(Search(candidates), Search(), Reranker())
        query = "học phí năm 2026"
        self.assertEqual([hit.chunk.chunk_id for hit in search.retrieve(query)],
                         ["hit0", "hit1", "hit2", "hit3", "hit4"])
        self.assertEqual([hit.chunk.chunk_id for hit in search.retrieve_by_year(query)[0].hits],
                         ["hit0", "hit1", "hit2"])

    def test_multiyear_retrieval_globally_ranks_deduplicated_top_three_per_year(self):
        data = {
            2024: [("a", 7), ("duplicate", 6), ("b", 5), ("c", 4)],
            2025: [("duplicate", 10), ("d", 9), ("e", 8), ("f", 7.5)],
            2026: [("g", 6), ("h", 2), ("i", 1)],
        }
        by_query = {
            f"học phí {year}": [
                Chunk(key, f"{year}-{key}", metadata={"effective_year": year}) for key, _ in rows
            ]
            for year, rows in data.items()
        }
        rerank = TextReranker({f"{year}-{key}": score for year, rows in data.items() for key, score in rows})
        search = self.make_retriever(QuerySearch(by_query), Search(), rerank)
        hits = search.retrieve("học phí 2024, 2025 và 2026")
        self.assertEqual([(hit.chunk.chunk_id, hit.rerank_score) for hit in hits],
                         [("duplicate", 10), ("d", 9), ("e", 8), ("a", 7), ("g", 6)])

    def test_retrieve_by_year_top3_per_year_empty_year_and_order(self):
        hits = {year: [chunk(f"{year}-{i}", metadata={"effective_year": year}) for i in range(5)]
                for year in (2023, 2024)}
        dense = QuerySearch({f"học phí {year}": chunks for year, chunks in hits.items()})
        rerank = TextReranker()
        search = self.make_retriever(dense, Search(), rerank)
        plan = make_plan("học phí 2023 và 2024 và 2025", (2023, 2024, 2025), subqueries=(
            YearQuery(2023, "học phí 2023"), YearQuery(2024, "học phí 2024")))
        with patch.object(retriever, "plan_retrieval", return_value=plan):
            entries = search.retrieve_by_year("học phí 2023 và 2024 và 2025")
        self.assertEqual([(entry.year, entry.query) for entry in entries],
                         [(2023, "học phí 2023"), (2024, "học phí 2024"), (2025, "học phí 2023 và 2024 và 2025")])
        self.assertEqual([len(entry.hits) for entry in entries], [3, 3, 0])
        for entry in entries[:2]:
            self.assertTrue(all(hit.chunk.metadata["effective_year"] == entry.year for hit in entry.hits))
        self.assertEqual(len(rerank.batches), 2)

    def test_retrieve_by_year_requires_exact_effective_year_and_valid_per_year(self):
        candidate = chunk("x", status="archived", metadata={"effective_year": 2024})
        missing = chunk("y", status="active")
        wrong = chunk("z", status="active", metadata={"effective_year": 2023})
        dense = QuerySearch({"học phí 2024": [candidate, missing, wrong]})
        search = self.make_retriever(dense, Search(), Reranker())
        entries = search.retrieve_by_year("HỌC PHÍ 2024")
        self.assertEqual([(entry.year, [hit.chunk.chunk_id for hit in entry.hits]) for entry in entries],
                         [(2024, ["x"])])
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                search.retrieve_by_year("học phí 2024", per_year=bad)
        self.assertEqual(search.retrieve_by_year("   "), [])

    def test_non_year_plan_years_filter_effective_year_but_allow_missing(self):
        flat_plan = make_plan("học phí", (2024,), subqueries=())
        inside = chunk("in", metadata={"effective_year": 2024})
        absent = chunk("none")
        outside = chunk("out", metadata={"effective_year": 2023})
        search = self.make_retriever(Search([inside, absent, outside]), Search(), Reranker())
        with patch.object(retriever, "plan_retrieval", return_value=flat_plan):
            result = search.retrieve("học phí")
        self.assertEqual([hit.chunk.chunk_id for hit in result], ["in", "none"])
        entries = search.retrieve_by_year("học phí")
        self.assertEqual(entries, [])

    def test_retrieve_by_year_deterministic_when_plan_order_differs_and_subqueries_repeat(self):
        def custom_plan(query):
            return RetrievalPlan(query, (2024, 2023), False, ("active", "archived"),
                                 (YearQuery(2023, "a"), YearQuery(2024, "b"), YearQuery(2024, "c")))
        dense = QuerySearch({"a": [chunk("a1", metadata={"effective_year": 2023})],
                             "b": [chunk("b1", metadata={"effective_year": 2024}),
                                   chunk("b2", metadata={"effective_year": 2024})],
                             "c": [chunk("b2", metadata={"effective_year": 2024}),
                                   chunk("b3", metadata={"effective_year": 2024})]})
        search = self.make_retriever(dense, Search(), TextReranker({"text for b1": 1.0, "text for b2": 3.0,
                                                                    "text for b3": 2.0}))
        with patch.object(retriever, "plan_retrieval", side_effect=custom_plan):
            entries = search.retrieve_by_year("q")
        self.assertEqual([entry.year for entry in entries], [2024, 2023])
        self.assertEqual([hit.chunk.chunk_id for hit in entries[0].hits], ["b2", "b3", "b1"])
        self.assertEqual([hit.chunk.chunk_id for hit in entries[1].hits], ["a1"])
        self.assertEqual(entries[0].query, "q")
        self.assertEqual(entries[1].query, "a")
