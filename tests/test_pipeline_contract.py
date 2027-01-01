"""Contract regression tests for ``app.pipeline_index`` and ``Retriever.from_pipeline_index``.

Fully offline: no chromadb/rank_bm25 required, no model weights loaded, no
network calls. The adapter module is imported lazily so the rest of the suite
collects even before ``app.pipeline_index`` exists.

Pickle note: these tests write trusted pickle fixtures from this test module
and read them back in the same process to exercise the adapter's payload and
corruption validation; they never unpickle external or user-supplied files.
"""

import importlib
import os
import pickle
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.retriever import Retriever
from data_pipeline import build_index as pipeline_build
from shared import config
from shared.schema import Chunk, IndexNotReadyError

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_VERSION = "uit_vn_regex_v2"
RERANKER_DEFAULT = "BAAI/bge-reranker-v2-m3"


def _pi():
    return importlib.import_module("app.pipeline_index")


class _FakeBM25:
    """Picklable stand-in for rank_bm25.BM25Okapi (module-level on purpose)."""

    def __init__(self, scores=(1.0,)):
        self.scores = list(scores)
        self.calls = []

    def get_scores(self, tokens):
        self.calls.append(list(tokens))
        return np.asarray(self.scores, dtype=float)


def _payload(chunk_ids, scores=None, *, tokenizer=TOKENIZER_VERSION):
    ids = list(chunk_ids)
    if scores is None:
        scores = [float(len(ids) - i) for i in range(len(ids))]
    return {
        "bm25": _FakeBM25(scores),
        "chunk_ids": ids,
        "tokenizer": tokenizer,
        "n_docs": len(ids),
        "avg_doc_len": 4.0,
    }


def _write_pickle(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


class TokenizerParityTests(unittest.TestCase):
    SAMPLES = [
        "Xét học bổng môn IT007, CS116, SE104, MA006 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD",
        "Nghị định 238/2025/NĐ-CP; Quyết định số 790/QĐ-ĐHCNTT ngày 28/9/2022",
        "Mã ngành 7480201 (Công nghệ Thông tin), học phí 8.000.000 đồng/học kỳ",
        unicodedata.normalize(
            "NFD",
            "Xét học bổng môn IT007 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD",
        ),
        "",
        "   ",
        "IT007.L01",
        "it007.l01 IT007.L01",
        "quyết định số 790/qđ-đhcntt",
        "QUYẾT ĐỊNH SỐ 790/QĐ-ĐHCNTT",
        "QĐ 123/QD",
        "qđ 123/qd",
    ]

    def test_tokenizer_version_matches_pipeline(self):
        pi = _pi()
        self.assertEqual(pi.BM25_TOKENIZER_VERSION, TOKENIZER_VERSION)
        self.assertEqual(pi.BM25_TOKENIZER_VERSION, pipeline_build._BM25_TOKENIZER_VERSION)

    def test_tokenize_vi_matches_pipeline_tokenizer_exactly(self):
        pi = _pi()
        for sample in self.SAMPLES:
            with self.subTest(sample=sample[:40]):
                self.assertEqual(pi.tokenize_vi(sample), pipeline_build.tokenize_vi(sample))

    def test_doc_prefixed_folding_and_case_folding(self):
        pi = _pi()
        self.assertEqual(pi.tokenize_vi("QĐ 123/QD"), ["qđ123/qd"])
        self.assertEqual(pi.tokenize_vi("qđ 123/qd"), ["qđ123/qd"])
        self.assertEqual(pi.tokenize_vi("QĐ 123/QĐ-ĐHCNTT"), ["qđ123/qđ-đhcntt"])
        self.assertEqual(pi.tokenize_vi("IT007"), pi.tokenize_vi("it007"))
        self.assertEqual(pi.tokenize_vi(""), [])

    def test_nfd_input_matches_nfc_tokenization(self):
        pi = _pi()
        nfc = "Quyết định số 790/QĐ-ĐHCNTT"
        nfd = unicodedata.normalize("NFD", nfc)
        self.assertEqual(pi.tokenize_vi(nfd), pi.tokenize_vi(nfc))
        self.assertEqual(pi.tokenize_vi(nfc), pipeline_build.tokenize_vi(nfc))


class DefaultPathAndConfigTests(unittest.TestCase):
    def test_default_paths_match_shared_config(self):
        pi = _pi()
        self.assertEqual(pi.DEFAULT_VECTOR_DIR, config.VECTOR_STORE_DIR / "chroma")
        self.assertEqual(pi.DEFAULT_BM25_PATH, config.BM25_INDEX_PATH)
        self.assertTrue(pi.DEFAULT_VECTOR_DIR.as_posix().endswith("data/vector_store/chroma"))
        self.assertTrue(pi.DEFAULT_BM25_PATH.as_posix().endswith("data/bm25_index.pkl"))

    def _open_minimal(self, pi, *, vector_dir, bm25_path, env):
        payload = _payload(["a"])
        with patch.dict(os.environ, env, clear=False), \
                patch.object(pi, "open_collection", return_value=Mock(name="collection")) as open_collection, \
                patch.object(pi, "load_chunks", return_value=[Chunk("a", "học bổng")]), \
                patch.object(pi, "load_bm25_payload", return_value=payload), \
                patch.object(pi, "BGEReranker", return_value=Mock()):
            pi.open_pipeline_index(vector_dir=vector_dir, bm25_path=bm25_path, embed_query=lambda q: [0.1, 0.2])
        return open_collection

    def test_collection_name_comes_from_environment(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = root / "bm25_index.pkl"
            open_collection = self._open_minimal(
                pi, vector_dir=vector_dir, bm25_path=bm25_path, env={"COLLECTION_NAME": "custom_col"}
            )
        self.assertEqual(open_collection.call_args.args[0], vector_dir)
        self.assertEqual(open_collection.call_args.args[1], "custom_col")

    def test_default_collection_name_is_uit_rag(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = root / "bm25_index.pkl"
            with patch.dict(os.environ, {}, clear=True):
                open_collection = self._open_minimal(
                    pi, vector_dir=vector_dir, bm25_path=bm25_path, env={}
                )
                expected = config.get_collection_name()
        self.assertEqual(expected, "uit_rag")
        self.assertEqual(open_collection.call_args.args[1], expected)


class ReadOnlyIndexTests(unittest.TestCase):
    def test_missing_artifacts_raise_and_create_nothing(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = root / "bm25_index.pkl"
            with self.assertRaises(IndexNotReadyError):
                pi.open_pipeline_index(vector_dir=vector_dir, bm25_path=bm25_path)
            self.assertFalse(vector_dir.exists())
            self.assertFalse(bm25_path.exists())
            self.assertEqual(list(root.iterdir()), [])
            self.assertEqual(list(root.rglob("*")), [])

    def test_missing_vector_dir_only_does_not_create_it(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = _write_pickle(root / "bm25_index.pkl", _payload(["a"]))
            before = sorted(p.relative_to(root) for p in root.rglob("*"))
            with self.assertRaises(IndexNotReadyError):
                pi.open_pipeline_index(vector_dir=vector_dir, bm25_path=bm25_path)
            self.assertFalse(vector_dir.exists())
            self.assertFalse(vector_dir.parent.exists())
            self.assertEqual(sorted(p.relative_to(root) for p in root.rglob("*")), before)


class PayloadValidationTests(unittest.TestCase):
    def _assert_invalid(self, payload):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            path = _write_pickle(Path(raw) / "bm25.pkl", payload)
            with self.assertRaises(IndexNotReadyError):
                pi.load_bm25_payload(path)

    def test_wrong_tokenizer_version_rejected(self):
        self._assert_invalid(_payload(["a"], tokenizer="uit_vn_regex_v1"))

    def test_missing_keys_rejected(self):
        good = _payload(["a"])
        for key in ("bm25", "chunk_ids", "tokenizer"):
            with self.subTest(missing=key):
                broken = dict(good)
                broken.pop(key)
                self._assert_invalid(broken)

    def test_bad_chunk_ids_rejected(self):
        bad_ids = [
            (["a", "a"], [1.0, 2.0]),
            (["a", ""], [1.0, 2.0]),
            (["a", "  "], [1.0, 2.0]),
            (["a", 3], [1.0, 2.0]),
            (["a", None], [1.0, 2.0]),
            ("ab", None),
            ([], None),
        ]
        for ids, scores in bad_ids:
            with self.subTest(ids=ids):
                payload = {
                    "bm25": _FakeBM25([1.0, 2.0] if scores is None else scores),
                    "chunk_ids": ids,
                    "tokenizer": TOKENIZER_VERSION,
                    "n_docs": 2 if scores is not None else len(ids),
                }
                self._assert_invalid(payload)

    def test_n_docs_mismatch_rejected(self):
        payload = _payload(["a", "b"])
        payload["n_docs"] = 3
        self._assert_invalid(payload)

    def test_bm25_without_callable_get_scores_rejected(self):
        for bm25 in (None, object(), SimpleNamespace(get_scores=5), SimpleNamespace(get_scores=None)):
            with self.subTest(bm25=bm25):
                payload = _payload(["a"])
                payload["bm25"] = bm25
                self._assert_invalid(payload)

    def test_corrupt_pickle_rejected(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "bm25_index.pkl"
            path.write_bytes(b"this is not a pickle at all")
            with self.assertRaises(IndexNotReadyError):
                pi.load_bm25_payload(path)
            path.write_bytes(b"")
            with self.assertRaises(IndexNotReadyError):
                pi.load_bm25_payload(path)

    def test_missing_file_rejected(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "does_not_exist.pkl"
            with self.assertRaises(IndexNotReadyError):
                pi.load_bm25_payload(path)
            self.assertFalse(path.exists())

    def test_valid_payload_loads(self):
        pi = _pi()
        with tempfile.TemporaryDirectory() as raw:
            path = _write_pickle(Path(raw) / "bm25.pkl", _payload(["a", "b"]))
            loaded = pi.load_bm25_payload(path)
        self.assertEqual(loaded["chunk_ids"], ["a", "b"])
        self.assertEqual(loaded["tokenizer"], TOKENIZER_VERSION)


class PipelineBM25SearchTests(unittest.TestCase):
    def test_out_of_sync_chunk_ids_raise(self):
        pi = _pi()
        chunks = {"a": Chunk("a", "học bổng")}
        with self.assertRaises(IndexNotReadyError):
            search = pi.PipelineBM25Search(_payload(["a", "missing"], [1.0, 2.0]), chunks)
            search.search("học bổng", 5)

    def test_bad_scores_raise_value_error(self):
        pi = _pi()
        chunks = {"a": Chunk("a", "học bổng"), "b": Chunk("b", "học bổng khác")}
        cases = [
            [1.0],             # wrong length
            [1.0, 2.0, 3.0],   # wrong length
            [float("nan"), 1.0],
            [1.0, float("inf")],
        ]
        for scores in cases:
            with self.subTest(scores=scores):
                search = pi.PipelineBM25Search(_payload(["a", "b"], scores), chunks)
                with self.assertRaises(ValueError):
                    search.search("học bổng", 5)

    def test_non_positive_limit_and_empty_query_skip_scoring(self):
        pi = _pi()
        chunks = {"a": Chunk("a", "học bổng")}
        payload = _payload(["a"])
        search = pi.PipelineBM25Search(payload, chunks)
        for limit in (0, -1):
            self.assertEqual(search.search("học bổng", limit), [])
        self.assertEqual(search.search("", 3), [])
        self.assertEqual(search.search("   ", 3), [])
        self.assertEqual(payload["bm25"].calls, [])

    def test_score_ties_break_by_chunk_id(self):
        pi = _pi()
        chunks = {key: Chunk(key, "học bổng") for key in ("c", "a", "b")}
        search = pi.PipelineBM25Search(_payload(["c", "a", "b"], [2.0, 2.0, 2.0]), chunks)
        self.assertEqual([c.chunk_id for c in search.search("học bổng", 3)], ["a", "b", "c"])

    def test_zero_and_negative_scores_excluded(self):
        pi = _pi()
        chunks = {key: Chunk(key, "học bổng") for key in ("a", "b", "c", "d")}
        search = pi.PipelineBM25Search(_payload(["a", "b", "c", "d"], [3.0, 0.0, -1.0, 1.0]), chunks)
        self.assertEqual([c.chunk_id for c in search.search("học bổng", 10)], ["a", "d"])

    def test_limit_truncates_sorted_results(self):
        pi = _pi()
        chunks = {key: Chunk(key, "học bổng") for key in ("a", "b", "c")}
        search = pi.PipelineBM25Search(_payload(["a", "b", "c"], [1.0, 3.0, 2.0]), chunks)
        self.assertEqual([c.chunk_id for c in search.search("học bổng", 2)], ["b", "c"])

    def test_query_is_tokenized_with_injected_tokenizer(self):
        pi = _pi()
        chunks = {"a": Chunk("a", "học bổng")}
        payload = _payload(["a"])
        seen = []

        def tokenizer(text):
            seen.append(text)
            return ["custom", "tokens"]

        search = pi.PipelineBM25Search(payload, chunks, tokenizer=tokenizer)
        search.search("Học Bổng IT007", 5)
        self.assertEqual(seen, ["Học Bổng IT007"])
        self.assertEqual(payload["bm25"].calls, [["custom", "tokens"]])


class EmbeddingConfigTests(unittest.TestCase):
    def _fake_torch(self, cuda_available):
        float16 = object()
        float32 = object()
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda_available),
            float16=float16,
            float32=float32,
        )
        return torch, float16, float32

    def _build(self, *, env, cuda_available=False):
        pi = _pi()
        torch, float16, float32 = self._fake_torch(cuda_available)
        model = Mock(name="SentenceTransformer instance")
        model.encode.return_value = np.asarray([[0.1, 0.2]], dtype=np.float64)
        ctor = Mock(return_value=model)
        st = SimpleNamespace(SentenceTransformer=ctor)
        with patch.dict(sys.modules, {"sentence_transformers": st, "torch": torch}), \
                patch.dict(os.environ, env, clear=True):
            embed_query = pi.build_embed_query("BAAI/bge-m3")
            out = embed_query("học bổng")
        return ctor, model, out, float16, float32

    def test_cpu_float32_env_mapping_and_encode_options(self):
        ctor, model, out, _, float32 = self._build(
            env={"EMBEDDING_DEVICE": "cpu", "EMBEDDING_DTYPE": "float32", "EMBEDDING_MAX_SEQ_LENGTH": "768"}
        )
        self.assertEqual(ctor.call_args.args[0], "BAAI/bge-m3")
        kwargs = ctor.call_args.kwargs
        self.assertEqual(kwargs["device"], "cpu")
        self.assertTrue(kwargs["local_files_only"])
        self.assertFalse(kwargs["trust_remote_code"])
        self.assertIs(kwargs["model_kwargs"]["dtype"], float32)
        self.assertEqual(model.max_seq_length, 768)
        encode_call = model.encode.call_args
        self.assertEqual(encode_call.args[0], ["học bổng"])
        encode_kwargs = encode_call.kwargs
        self.assertTrue(encode_kwargs["normalize_embeddings"])
        self.assertTrue(encode_kwargs["convert_to_numpy"])
        self.assertFalse(encode_kwargs["show_progress_bar"])
        self.assertEqual(out, [float(np.float32(0.1)), float(np.float32(0.2))])
        self.assertTrue(all(isinstance(v, float) for v in out))

    def test_cuda_auto_uses_float16_sentinel(self):
        ctor, _, _, float16, _ = self._build(env={}, cuda_available=True)
        self.assertEqual(ctor.call_args.kwargs["device"], "cuda")
        self.assertIs(ctor.call_args.kwargs["model_kwargs"]["dtype"], float16)

    def test_cpu_auto_uses_float32_sentinel(self):
        ctor, _, _, _, float32 = self._build(env={}, cuda_available=False)
        self.assertEqual(ctor.call_args.kwargs["device"], "cpu")
        self.assertIs(ctor.call_args.kwargs["model_kwargs"]["dtype"], float32)

    def test_explicit_cuda_float16(self):
        ctor, _, _, float16, _ = self._build(
            env={"EMBEDDING_DEVICE": "cuda", "EMBEDDING_DTYPE": "float16"}, cuda_available=False
        )
        self.assertEqual(ctor.call_args.kwargs["device"], "cuda")
        self.assertIs(ctor.call_args.kwargs["model_kwargs"]["dtype"], float16)

    def test_model_resolution_priority(self):
        pi = _pi()
        cases = [
            ({"RAG_UIT_EMBEDDING_MODEL": "x/from-rag", "EMBEDDING_MODEL": "x/base"}, None, "x/from-rag"),
            ({"EMBEDDING_MODEL": "x/base"}, None, "x/base"),
            ({}, None, "BAAI/bge-m3"),
            ({"RAG_UIT_EMBEDDING_MODEL": "x/from-rag", "EMBEDDING_MODEL": "x/base"}, "x/explicit", "x/explicit"),
            ({"EMBEDDING_MODEL": "x/base"}, "x/explicit", "x/explicit"),
            ({"RAG_UIT_EMBEDDING_MODEL": "  ", "EMBEDDING_MODEL": "x/base"}, None, "x/base"),
        ]
        for env, explicit, expected in cases:
            with self.subTest(env=env, explicit=explicit):
                with patch.dict(os.environ, env, clear=True):
                    actual = (pi.resolve_embedding_model() if explicit is None
                              else pi.resolve_embedding_model(explicit))
                    self.assertEqual(actual, expected)

    def test_resolve_embedding_model_strips_whitespace(self):
        pi = _pi()
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "  x/rag  "}, clear=True):
            self.assertEqual(pi.resolve_embedding_model(), "x/rag")
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "  x/base  "}, clear=True):
            self.assertEqual(pi.resolve_embedding_model(), "x/base")


class FakeReranker:
    def __init__(self, model_name=RERANKER_DEFAULT):
        self.model_name = model_name
        self.batches = []

    def score(self, pairs):
        self.batches.append(list(pairs))
        return [float(len(pairs) - i) for i in range(len(pairs))]


class AdapterIntegrationTests(unittest.TestCase):
    def _chunks(self):
        return [
            Chunk("active1", "học bổng IT007 active", "active", "2025-01-01",
                  {"status": "active", "effective_year": 2025}),
            Chunk("super1", "học bổng IT007 superseded", "superseded", "2024-01-01",
                  {"status": "superseded", "effective_year": 2025}),
            Chunk("arch24", "học bổng IT007 archived 2024", "archived", "2024-01-01",
                  {"status": "archived", "effective_year": 2024}),
        ]

    def _open(self, *, chunks, bm25_payload, reranker_kwargs=None, embed=None, dense_ids=()):
        pi = _pi()
        reranker = FakeReranker()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = _write_pickle(root / "bm25_index.pkl", bm25_payload)
            by_id = {chunk.chunk_id: chunk for chunk in chunks}
            collection = Mock(name="collection")
            collection.count.return_value = max(1, len(dense_ids))
            collection.query.return_value = {
                "ids": [list(dense_ids)],
                "documents": [[by_id[cid].text for cid in dense_ids]],
                "metadatas": [[dict(by_id[cid].metadata) for cid in dense_ids]],
            }
            embed = embed or (lambda q: [0.1, 0.2])
            expected_collection = config.get_collection_name()
            with patch.object(pi, "open_collection", return_value=collection) as open_collection, \
                    patch.object(pi, "load_chunks", return_value=list(chunks)), \
                    patch.object(pi, "load_bm25_payload", side_effect=lambda path=None: pickle.loads(bm25_path.read_bytes())), \
                    patch.object(pi, "BGEReranker", return_value=reranker) as reranker_cls:
                kwargs = dict(vector_dir=vector_dir, bm25_path=bm25_path, embed_query=embed)
                if reranker_kwargs:
                    kwargs.update(reranker_kwargs)
                retriever = Retriever.from_pipeline_index(**kwargs)
        return retriever, open_collection, reranker_cls, reranker, collection, expected_collection

    def test_retriever_uses_pipeline_artifacts_and_reranks(self):
        chunks = self._chunks()
        payload = _payload([c.chunk_id for c in chunks], [3.0, 2.0, 1.0])
        retriever, open_collection, reranker_cls, reranker, _, expected_collection = self._open(
            chunks=chunks, bm25_payload=payload, dense_ids=("active1",)
        )
        self.assertIsInstance(retriever, Retriever)
        self.assertEqual(open_collection.call_args.args[1], expected_collection)
        reranker_cls.assert_called_once_with(RERANKER_DEFAULT)
        self.assertEqual(reranker.model_name, RERANKER_DEFAULT)

        hits = retriever.retrieve("học bổng")
        ids = [hit.chunk.chunk_id for hit in hits]
        self.assertIn("active1", ids)
        self.assertNotIn("super1", ids)
        self.assertNotIn("arch24", ids)
        self.assertEqual(len(reranker.batches), 1)
        reranked_texts = [text for _, text in reranker.batches[0]]
        self.assertIn("học bổng IT007 active", reranked_texts)
        self.assertNotIn("học bổng IT007 superseded", reranked_texts)

    def test_dense_and_sparse_fuse_with_rrf(self):
        chunks = self._chunks()
        payload = _payload([c.chunk_id for c in chunks], [3.0, 2.0, 1.0])
        retriever, _, _, reranker, collection, _ = self._open(
            chunks=chunks, bm25_payload=payload, dense_ids=("arch24",)
        )
        hits = retriever.retrieve("học bổng")
        ids = [hit.chunk.chunk_id for hit in hits]
        self.assertNotIn("super1", ids)
        self.assertIn("active1", ids)
        self.assertEqual(collection.query.call_count, 1)
        self.assertEqual(
            collection.query.call_args.kwargs["n_results"],
            min(20, collection.count.return_value),
        )
        self.assertEqual(reranker.batches[0][0][0], "học bổng")

    def test_reranker_model_override_and_min_score(self):
        chunks = self._chunks()
        payload = _payload([c.chunk_id for c in chunks], [3.0, 2.0, 1.0])
        retriever, _, reranker_cls, _, _, _ = self._open(
            chunks=chunks, bm25_payload=payload, dense_ids=("active1",),
            reranker_kwargs={"reranker_model": "local/reranker", "min_score": 10.0},
        )
        reranker_cls.assert_called_once_with("local/reranker")
        self.assertEqual(retriever.retrieve("học bổng"), [])

    def test_explicit_embed_query_is_used_by_dense_search(self):
        chunks = self._chunks()
        payload = _payload([c.chunk_id for c in chunks], [3.0, 2.0, 1.0])
        embed = Mock(return_value=[0.5, 0.5])
        retriever, _, _, _, collection, _ = self._open(
            chunks=chunks, bm25_payload=payload, embed=embed, dense_ids=("active1",)
        )
        retriever.retrieve("học bổng")
        embed.assert_called_once_with("học bổng")
        self.assertEqual(collection.query.call_args.kwargs["query_embeddings"], [[0.5, 0.5]])

    def test_year_query_filters_effective_year_and_allows_archived(self):
        chunks = self._chunks()
        payload = _payload([c.chunk_id for c in chunks], [3.0, 2.0, 1.0])
        retriever, _, _, _, _, _ = self._open(
            chunks=chunks, bm25_payload=payload, dense_ids=("active1", "arch24")
        )
        hits = retriever.retrieve("học bổng 2024")
        ids = [hit.chunk.chunk_id for hit in hits]
        self.assertIn("arch24", ids)
        self.assertNotIn("active1", ids)
        self.assertNotIn("super1", ids)

    def test_from_pipeline_index_delegates_to_open_pipeline_index(self):
        pi = _pi()
        self.assertTrue(hasattr(Retriever, "from_pipeline_index"))
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = root / "bm25_index.pkl"
            embed = lambda q: [0.1]
            with patch.object(pi, "open_pipeline_index", return_value="sentinel") as open_pipeline_index:
                result = Retriever.from_pipeline_index(
                    embed_query=embed, vector_dir=vector_dir, bm25_path=bm25_path,
                    collection_name="custom_col", reranker_model="local/rr", min_score=0.5,
                )
        self.assertEqual(result, "sentinel")
        open_pipeline_index.assert_called_once_with(
            embed_query=embed, vector_dir=vector_dir, bm25_path=bm25_path,
            collection_name="custom_col", reranker_model="local/rr", min_score=0.5,
        )

    def test_open_pipeline_index_builds_embed_query_when_not_given(self):
        pi = _pi()
        chunks = self._chunks()
        payload = _payload([c.chunk_id for c in chunks], [3.0, 2.0, 1.0])
        built = Mock(return_value=[0.3, 0.4])
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            vector_dir = root / "vector_store" / "chroma"
            bm25_path = _write_pickle(root / "bm25_index.pkl", payload)
            collection = Mock(name="collection")
            collection.count.return_value = 1
            collection.query.return_value = {
                "ids": [["active1"]], "documents": [[chunks[0].text]],
                "metadatas": [[dict(chunks[0].metadata)]],
            }
            with patch.object(pi, "open_collection", return_value=collection), \
                    patch.object(pi, "load_chunks", return_value=list(chunks)), \
                    patch.object(pi, "load_bm25_payload", side_effect=lambda path=None: pickle.loads(bm25_path.read_bytes())), \
                    patch.object(pi, "BGEReranker", return_value=FakeReranker()), \
                    patch.object(pi, "build_embed_query", return_value=built) as build:
                retriever = pi.open_pipeline_index(
                    vector_dir=vector_dir, bm25_path=bm25_path, embedding_model="local/embed"
                )
                retriever.retrieve("học bổng")
        build.assert_called_once_with("local/embed")
        built.assert_called_once_with("học bổng")


class NoHeavyImportsTests(unittest.TestCase):
    def test_importing_adapter_does_not_import_heavy_modules(self):
        code = (
            "import sys\n"
            "import app.pipeline_index\n"
            "heavy = [m for m in ('sentence_transformers', 'torch', 'chromadb', 'rank_bm25') if m in sys.modules]\n"
            "assert not heavy, f'heavy modules imported: {heavy}'\n"
        )
        env = {k: v for k, v in os.environ.items()
               if k not in ("COLLECTION_NAME", "EMBEDDING_MODEL", "RAG_UIT_EMBEDDING_MODEL")}
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", code],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)


if __name__ == "__main__":
    unittest.main()
