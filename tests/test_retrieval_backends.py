import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import retrieval_backends
from shared.schema import Chunk, IndexNotReadyError


class RetrievalBackendTests(unittest.TestCase):
    backends = retrieval_backends
    def test_open_existing_without_embedding_function(self):
        client = Mock()
        chroma = SimpleNamespace(PersistentClient=Mock(return_value=client), Settings=Mock())
        path = Path(__file__).parent
        with patch.dict(sys.modules, {"chromadb": chroma}):
            self.assertIs(self.backends.open_collection(path, "chunks"), client.get_collection.return_value)
            with self.assertRaises(IndexNotReadyError):
                self.backends.open_collection(path / "nonexistent-index", "chunks")
        chroma.Settings.assert_called_once_with(anonymized_telemetry=False)
        chroma.PersistentClient.assert_called_once_with(path=str(path), settings=chroma.Settings.return_value)
        client.get_collection.assert_called_once_with(name="chunks", embedding_function=None)

    def test_open_collection_wraps_missing_chromadb_as_index_not_ready(self):
        path = Path(__file__).parent
        with patch.dict(sys.modules, {"chromadb": None}):
            with self.assertRaises(IndexNotReadyError) as raised:
                self.backends.open_collection(path, "chunks")
        self.assertIn("Vector store is not ready", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, ModuleNotFoundError)

    def test_open_collection_wraps_client_open_failure_as_index_not_ready(self):
        path = Path(__file__).parent
        error = RuntimeError("corrupt sqlite index")
        chroma = SimpleNamespace(PersistentClient=Mock(side_effect=error), Settings=Mock())
        with patch.dict(sys.modules, {"chromadb": chroma}):
            with self.assertRaises(IndexNotReadyError) as raised:
                self.backends.open_collection(path, "chunks")
        self.assertIn("Vector store is not ready", str(raised.exception))
        self.assertIs(raised.exception.__cause__, error)

    def test_open_collection_wraps_os_and_value_open_failures(self):
        path = Path(__file__).parent
        for error in (OSError("locked"), ValueError("bad settings")):
            with self.subTest(error=error):
                chroma = SimpleNamespace(PersistentClient=Mock(side_effect=error), Settings=Mock())
                with patch.dict(sys.modules, {"chromadb": chroma}):
                    with self.assertRaises(IndexNotReadyError) as raised:
                        self.backends.open_collection(path, "chunks")
                self.assertIn("Vector store is not ready", str(raised.exception))
                self.assertIs(raised.exception.__cause__, error)

    def test_open_collection_missing_dir_wins_before_chromadb_import(self):
        chroma = SimpleNamespace(PersistentClient=Mock(), Settings=Mock())
        with patch.dict(sys.modules, {"chromadb": chroma}):
            with self.assertRaisesRegex(IndexNotReadyError, "does not exist"):
                self.backends.open_collection(Path(__file__).parent / "nonexistent-index", "chunks")
        chroma.PersistentClient.assert_not_called()

    def test_dense_query_uses_embedding_and_preserves_rank_and_metadata(self):
        collection = Mock()
        collection.count.return_value = 2
        collection.query.return_value = {"ids": [["b", "a"]], "documents": [["B", "A"]],
                                         "metadatas": [[None, {"status": "current", "published_date": "2026-01-01"}]]}
        embed = Mock(return_value=[0.25, 0.75])
        result = self.backends.ChromaDenseSearch(collection, embed).search("question", 4)
        self.assertEqual(result, [Chunk("b", "B"), Chunk("a", "A", "current", "2026-01-01",
                                                       {"status": "current", "published_date": "2026-01-01"})])
        embed.assert_called_once_with("question")
        collection.query.assert_called_once_with(query_embeddings=[[0.25, 0.75]], n_results=2,
                                                 include=["documents", "metadatas"])

    def test_snapshot_reads_bounded_pages_and_sorts_ids(self):
        collection = Mock()
        collection.count.return_value = 3
        collection.get.side_effect = [
            {"ids": ["c", "b"], "documents": ["C", "B"], "metadatas": [None, None]},
            {"ids": ["a"], "documents": ["A"], "metadatas": [None]},
        ]
        self.assertEqual(self.backends.load_chunks(collection, batch_size=2),
                         [Chunk("a", "A"), Chunk("b", "B"), Chunk("c", "C")])
        self.assertEqual([call.kwargs for call in collection.get.call_args_list], [
            {"limit": 2, "offset": 0, "include": ["documents", "metadatas"]},
            {"limit": 1, "offset": 2, "include": ["documents", "metadatas"]},
        ])

    def test_snapshot_rejects_count_change_or_duplicate_ids(self):
        for counts, ids in [([2, 3], ["a", "b"]), ([2, 2], ["a", "a"])]:
            with self.subTest(counts=counts, ids=ids):
                collection = Mock()
                collection.count.side_effect = counts
                collection.get.return_value = {"ids": ids, "documents": ["A", "B"], "metadatas": [None, None]}
                with self.assertRaisesRegex(RuntimeError, "snapshot mismatch"):
                    self.backends.load_chunks(collection)

    def test_empty_collection_raises_index_not_ready(self):
        collection = Mock()
        collection.count.return_value = 0
        embed = Mock()
        with self.assertRaises(IndexNotReadyError):
            self.backends.load_chunks(collection)
        with self.assertRaises(IndexNotReadyError):
            self.backends.ChromaDenseSearch(collection, embed).search("question", 3)
        embed.assert_not_called()
        collection.get.assert_not_called()
        collection.query.assert_not_called()

    def test_missing_status_metadata_falls_back_to_active(self):
        self.assertEqual(retrieval_backends._chunks(["a"], ["A"], [None]),
                         [Chunk("a", "A", "active")])
        self.assertEqual(retrieval_backends._chunks(["a"], ["A"], [{"status": ""}]),
                         [Chunk("a", "A", "active", metadata={"status": ""})])
        self.assertEqual(retrieval_backends._chunks(["a"], ["A"], [{"status": "archived"}]),
                         [Chunk("a", "A", "archived", metadata={"status": "archived"})])

    def test_snapshot_requires_document_text(self):
        collection = Mock()
        collection.count.return_value = 1
        for document in (None, " \t"):
            with self.subTest(document=document):
                collection.get.return_value = {"ids": ["a"], "documents": [document], "metadatas": [None]}
                with self.assertRaisesRegex(IndexNotReadyError, "document"):
                    self.backends.load_chunks(collection)

    def test_bm25_requires_overlap_even_when_matches_score_nonpositive(self):
        ranker = Mock()
        ranker.get_scores.return_value = [-1.0, 10.0, 0.0, 0.0]
        rank_bm25 = SimpleNamespace(BM25Okapi=Mock(return_value=ranker))
        chunks = [Chunk("b", "học phí"), Chunk("x", "ký túc"), Chunk("c", "học bổng"), Chunk("a", "học kỳ")]
        with patch.dict(sys.modules, {"rank_bm25": rank_bm25}):
            search = self.backends.BM25Search(chunks)
            self.assertEqual(search.search("HỌC", 3), [chunks[3], chunks[2], chunks[0]])
            self.assertEqual(search.search("xyz", 3), [])
            self.assertEqual(search.search("HỌC", 1), [chunks[3]])
        ranker.get_scores.assert_called_with(["học"])

    def test_reranker_batches_raw_logits(self):
        pairs = [("query", "one"), ("query", "two")]

        class Model:
            def predict(self, sentences, *, activation_fn, apply_softmax):
                self.seen = (sentences, activation_fn(-3.0), apply_softmax)
                return [-3.0, 2.0]

        model = Model()
        factory = Mock(return_value=model)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(CrossEncoder=factory)}):
            reranker = self.backends.BGEReranker()
            self.assertEqual(reranker.score([]), [])
            factory.assert_not_called()
            self.assertEqual(reranker.score(pairs), [-3.0, 2.0])
        factory.assert_called_once_with("BAAI/bge-reranker-v2-m3", local_files_only=True)
        self.assertEqual(model.seen, (pairs, -3.0, False))

    def test_missing_reranker_dependency_or_unloadable_model_is_index_not_ready(self):
        error = ValueError("invalid local model")
        broken_model = SimpleNamespace(CrossEncoder=Mock(side_effect=error))
        for module, cause in ((None, ImportError), (broken_model, ValueError)):
            with self.subTest(cause=cause), patch.dict(sys.modules, {"sentence_transformers": module}):
                with self.assertRaises(IndexNotReadyError) as raised:
                    self.backends.BGEReranker().score([("query", "one")])
                self.assertIsInstance(raised.exception.__cause__, cause)

    def test_reranker_preserves_logit_positions_and_rejects_misaligned_scores(self):
        model = Mock()
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(CrossEncoder=Mock(return_value=model))}):
            reranker = self.backends.BGEReranker()
            model.predict.return_value = [2.0, float("inf")]
            self.assertEqual(reranker.score([("q", "one"), ("q", "two")]), [2.0, float("inf")])
            for scores in ([], [1.0, 2.0]):
                with self.subTest(scores=scores):
                    model.predict.return_value = scores
                    with self.assertRaisesRegex(ValueError, "^reranker must return one score per candidate$"):
                        reranker.score([("query", "one")])
