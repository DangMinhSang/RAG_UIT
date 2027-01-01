import math
import os
import pickle
import sys
import unittest
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import pipeline_index
from app.retriever import RERANKER_MODEL, Retriever
from shared import config
from shared.schema import Chunk, IndexNotReadyError


class FakeBM25:
    def __init__(self, scores=None, *, result=None):
        self.scores = [] if scores is None else list(scores)
        self.result = result
        self.calls = []

    def get_scores(self, tokens):
        self.calls.append(list(tokens))
        if self.result is not None:
            return self.result
        return list(self.scores)


def valid_payload(chunk_ids=("c1", "c2"), **overrides):
    payload = {
        "bm25": FakeBM25(),
        "chunk_ids": list(chunk_ids),
        "tokenizer": "uit_vn_regex_v2",
        "n_docs": len(chunk_ids),
        "avg_doc_len": 3.5,
    }
    payload.update(overrides)
    return payload


def write_payload(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)
    return path


class FakeTorch:
    def __init__(self, cuda_available=False):
        self.cuda = SimpleNamespace(is_available=Mock(return_value=cuda_available))
        self.float16 = "torch.float16"
        self.float32 = "torch.float32"


class FakeRow:
    def __init__(self, values):
        self.values = list(values)
        self.astype_calls = []

    def astype(self, dtype):
        self.astype_calls.append(dtype)
        return FakeRow([float(value) for value in self.values])

    def __iter__(self):
        return iter(self.values)


class FakeModel:
    def __init__(self, rows=None, *, set_max_seq_error=None):
        self.rows = rows if rows is not None else [[0.5, 0.25]]
        self.max_seq_length = None
        self.set_max_seq_error = set_max_seq_error
        self.encode_calls = []

    def encode(self, sentences, **kwargs):
        self.encode_calls.append((list(sentences), kwargs))
        return [FakeRow(row) for row in self.rows]


class TokenizerParityTests(unittest.TestCase):
    SAMPLES = (
        "IT007",
        "CS116",
        "QĐ 123/QD",
        "QĐ 123/QĐ-ĐHCNTT",
        "123/QD-DHCNTT",
        "238/2025/NĐ-CP",
        "8.000.000",
        "IT007.L01",
        "Xét học bổng môn IT007, CS116 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD",
        "Quy chế đăng ký tín chỉ năm học 2025–2026",
        unicodedata.normalize("NFD", "Học phí năm 2026, QĐ 123/QD, IT007"),
        "",
        "   ",
        "  \n\t ",
        "QÐ 123/QÐ",
    )

    def test_tokenizer_matches_pipeline_tokenize_vi(self):
        from data_pipeline.build_index import tokenize_vi as pipeline_tokenize

        for sample in self.SAMPLES:
            with self.subTest(sample=sample):
                self.assertEqual(pipeline_index.tokenize_vi(sample), pipeline_tokenize(sample))

    def test_tokenizer_version_constant(self):
        self.assertEqual(pipeline_index.BM25_TOKENIZER_VERSION, "uit_vn_regex_v2")

    def test_golden_examples(self):
        self.assertEqual(
            pipeline_index.tokenize_vi(
                "Xét học bổng môn IT007, CS116 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD"
            ),
            ["xét", "học", "bổng", "môn", "it007", "cs116", "theo", "quyết", "định",
             "số", "123/qd-dhcntt", "và", "qđ123/qd"],
        )
        self.assertEqual(pipeline_index.tokenize_vi("QĐ 123/QD"), ["qđ123/qd"])
        self.assertEqual(pipeline_index.tokenize_vi("QĐ-ĐHCNTT"), ["qđ", "đhcntt"])
        self.assertEqual(pipeline_index.tokenize_vi("8.000.000"), ["8.000.000"])
        self.assertEqual(pipeline_index.tokenize_vi("NFD"), ["nfd"])
        self.assertEqual(pipeline_index.tokenize_vi(unicodedata.normalize("NFD", "Học phí năm 2026")),
                         ["học", "phí", "năm", "2026"])

    def test_module_imports_no_pipeline_or_optional_heavy_deps(self):
        source = Path(pipeline_index.__file__).read_text(encoding="utf-8")
        self.assertNotIn("import data_pipeline", source)
        self.assertNotIn("from data_pipeline", source)
        self.assertNotIn("import rank_bm25", source)
        self.assertNotIn("import chromadb", source)
        self.assertNotIn("sentence_transformers", source.split("def build_embed_query")[0])


class PayloadValidationTests(unittest.TestCase):
    def test_missing_file_is_index_not_ready(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.pkl"
            with self.assertRaises(IndexNotReadyError):
                pipeline_index.load_bm25_payload(path)
            self.assertFalse(path.exists())

    def test_corrupt_or_unpicklable_file_is_index_not_ready(self):
        with TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "corrupt.pkl"
            corrupt.write_bytes(b"not a pickle")
            empty = Path(tmp) / "empty.pkl"
            empty.write_bytes(b"")
            with self.assertRaises(IndexNotReadyError):
                pipeline_index.load_bm25_payload(corrupt)
            with self.assertRaises(IndexNotReadyError):
                pipeline_index.load_bm25_payload(empty)

    def test_missing_unpicklable_module_is_index_not_ready(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "class.pkl"
            path.write_bytes(b"x")
            for error in (ModuleNotFoundError("No module named 'rank_bm25'"),
                          AttributeError("Can't get attribute 'BM25Okapi'")):
                with self.subTest(error=error), \
                        patch("app.pipeline_index.pickle.load", side_effect=error):
                    with self.assertRaises(IndexNotReadyError):
                        pipeline_index.load_bm25_payload(path)

    def test_valid_payload_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = write_payload(Path(tmp) / "bm25.pkl", valid_payload(("a", "b")))
            payload = pipeline_index.load_bm25_payload(path)
        self.assertEqual(payload["chunk_ids"], ["a", "b"])
        self.assertEqual(payload["tokenizer"], "uit_vn_regex_v2")
        self.assertEqual(payload["n_docs"], 2)

    def test_invalid_payloads_rejected(self):
        cases = [
            ("not a dict", "payload"),
            ([], "payload"),
            (valid_payload(bm25=None), "bm25"),
            (valid_payload(bm25="nope"), "bm25"),
            ({k: v for k, v in valid_payload().items() if k != "chunk_ids"}, "chunk_ids"),
            (valid_payload(chunk_ids=[]), "chunk_ids"),
            (valid_payload(chunk_ids=["a", "a"]), "chunk_ids"),
            (valid_payload(chunk_ids=["a", ""]), "chunk_ids"),
            (valid_payload(chunk_ids=["a", 1]), "chunk_ids"),
            (valid_payload(chunk_ids=["a", " "]), "chunk_ids"),
            ({**valid_payload(), "chunk_ids": "ab"}, "chunk_ids"),
            ({k: v for k, v in valid_payload().items() if k != "tokenizer"}, "tokenizer"),
            (valid_payload(tokenizer="other"), "tokenizer"),
            (valid_payload(tokenizer=None), "tokenizer"),
            (valid_payload(n_docs=5), "n_docs"),
            (valid_payload(n_docs=True), "n_docs"),
            (valid_payload(n_docs=2.0), "n_docs"),
        ]
        with TemporaryDirectory() as tmp:
            for index, (payload, label) in enumerate(cases):
                with self.subTest(index=index, label=label):
                    path = write_payload(Path(tmp) / f"p{index}.pkl", payload)
                    with self.assertRaises(IndexNotReadyError):
                        pipeline_index.load_bm25_payload(path)

    def test_n_docs_optional(self):
        payload = valid_payload()
        del payload["n_docs"]
        with TemporaryDirectory() as tmp:
            path = write_payload(Path(tmp) / "p.pkl", payload)
            self.assertEqual(pipeline_index.load_bm25_payload(path)["chunk_ids"], ["c1", "c2"])

    def test_loader_pickle_errors_wrapped(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.pkl"
            path.write_bytes(b"x")
            for error in (EOFError("eof"), pickle.UnpicklingError("bad"), OSError("io"),
                          AttributeError("attr"), ImportError("imp"), ValueError("val"),
                          TypeError("type")):
                with self.subTest(error=error):
                    with patch("app.pipeline_index.pickle.load", side_effect=error):
                        with self.assertRaises(IndexNotReadyError):
                            pipeline_index.load_bm25_payload(path)


class PipelineBM25SearchTests(unittest.TestCase):
    def chunks(self):
        return {
            "a": Chunk("a", "Học phí IT007"),
            "b": Chunk("b", "Học bổng CS116"),
            "c": Chunk("c", "Lịch thi"),
        }

    def test_limit_and_empty_tokens_short_circuit(self):
        bm25 = FakeBM25([1.0, 2.0, 3.0])
        search = pipeline_index.PipelineBM25Search(valid_payload(("a", "b", "c"), bm25=bm25), self.chunks())
        for limit in (0, -1):
            self.assertEqual(search.search("học phí", limit), [])
        calls = []
        def tokenizer(text):
            calls.append(text)
            return []
        search = pipeline_index.PipelineBM25Search(
            valid_payload(("a", "b", "c"), bm25=bm25), self.chunks(), tokenizer=tokenizer)
        self.assertEqual(search.search("!!!", 3), [])
        self.assertEqual(calls, ["!!!"])
        self.assertEqual(bm25.calls, [])

    def test_ranking_uses_positive_scores_tie_breaks_by_chunk_id_and_maps_chunks(self):
        chunks = self.chunks()
        bm25 = FakeBM25([2.0, 2.0, 0.0])
        search = pipeline_index.PipelineBM25Search(valid_payload(("b", "a", "c"), bm25=bm25), chunks)
        result = search.search("học phí IT007", 5)
        self.assertEqual([c.chunk_id for c in result], ["a", "b"])
        self.assertIs(result[0], chunks["a"])
        self.assertIs(result[1], chunks["b"])
        self.assertEqual(bm25.calls, [["học", "phí", "it007"]])

    def test_limit_truncates_after_sorting(self):
        bm25 = FakeBM25([1.0, 3.0, 2.0])
        search = pipeline_index.PipelineBM25Search(valid_payload(("a", "b", "c"), bm25=bm25), self.chunks())
        self.assertEqual([c.chunk_id for c in search.search("học", 2)], ["b", "c"])
        self.assertEqual([c.chunk_id for c in search.search("học", 1)], ["b"])

    def test_misaligned_or_non_finite_scores_raise_value_error(self):
        bad_results = ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0, math.nan, 0.0],
                       [1.0, math.inf, 0.0], [1.0, -math.inf, 0.0], [1.0, "x", 0.0])
        for result in bad_results:
            with self.subTest(result=result):
                bm25 = FakeBM25(result=result)
                search = pipeline_index.PipelineBM25Search(
                    valid_payload(("a", "b", "c"), bm25=bm25), self.chunks())
                with self.assertRaises(ValueError):
                    search.search("học", 3)

    def test_scored_missing_chunk_is_out_of_sync(self):
        bm25 = FakeBM25([0.0, 2.0])
        search = pipeline_index.PipelineBM25Search(valid_payload(("a", "missing"), bm25=bm25), self.chunks())
        with self.assertRaisesRegex(IndexNotReadyError, "out of sync"):
            search.search("học", 3)

    def test_unscored_missing_chunk_is_ignored(self):
        bm25 = FakeBM25([0.0, 2.0])
        chunks = {"b": Chunk("b", "Học bổng")}
        search = pipeline_index.PipelineBM25Search(valid_payload(("a", "b"), bm25=bm25), chunks)
        self.assertEqual([c.chunk_id for c in search.search("học", 3)], ["b"])

    def test_default_tokenizer_is_tokenize_vi(self):
        self.assertIs(pipeline_index.PipelineBM25Search.__init__.__kwdefaults__["tokenizer"],
                      pipeline_index.tokenize_vi)


class ResolveModelTests(unittest.TestCase):
    def test_explicit_wins_and_is_stripped(self):
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "/env/dir", "EMBEDDING_MODEL": "/cfg"}, clear=True):
            self.assertEqual(pipeline_index.resolve_embedding_model("  /explicit/dir  "), "/explicit/dir")

    def test_env_rag_uit_wins_over_config_and_strips(self):
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "  /env/dir  ", "EMBEDDING_MODEL": "/cfg"},
                        clear=True):
            self.assertEqual(pipeline_index.resolve_embedding_model(), "/env/dir")

    def test_falls_back_to_config_embedding_model(self):
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "  /cfg/model "}, clear=True):
            self.assertEqual(pipeline_index.resolve_embedding_model(), "/cfg/model")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(pipeline_index.resolve_embedding_model(), "BAAI/bge-m3")

    def test_blank_explicit_and_blank_env_fall_back(self):
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "   ", "EMBEDDING_MODEL": "custom/model"},
                        clear=True):
            self.assertEqual(pipeline_index.resolve_embedding_model("   "), "custom/model")


class BuildEmbedQueryTests(unittest.TestCase):
    def build(self, *, env=None, torch=None, model=None, factory=None):
        torch_module = torch if torch is not None else FakeTorch()
        model = model if model is not None else FakeModel()
        factory = factory if factory is not None else Mock(return_value=model)
        st = SimpleNamespace(SentenceTransformer=factory)
        env = env or {}
        with patch.dict(os.environ, env, clear=True), \
                patch.dict(sys.modules, {"torch": torch_module, "sentence_transformers": st}):
            embed = pipeline_index.build_embed_query()
        return embed, factory, model, torch_module

    def test_defaults_cpu_float32_max_seq_local_only_and_encode_flags(self):
        embed, factory, model, torch_module = self.build(
            env={"EMBEDDING_MODEL": "BAAI/bge-m3", "EMBEDDING_DEVICE": "auto",
                 "EMBEDDING_DTYPE": "auto", "EMBEDDING_MAX_SEQ_LENGTH": "384"})
        factory.assert_called_once_with(
            "BAAI/bge-m3", device="cpu", local_files_only=True, trust_remote_code=False,
            model_kwargs={"dtype": "torch.float32"})
        self.assertEqual(model.max_seq_length, 384)
        result = embed("học phí")
        self.assertEqual(result, [0.5, 0.25])
        self.assertEqual(model.encode_calls, [(["học phí"], {
            "batch_size": 1, "normalize_embeddings": True,
            "convert_to_numpy": True, "show_progress_bar": False})])

    def test_cuda_auto_uses_float16(self):
        torch_module = FakeTorch(cuda_available=True)
        embed, factory, model, _ = self.build(env={"EMBEDDING_DEVICE": "auto", "EMBEDDING_DTYPE": "auto"},
                                              torch=torch_module)
        factory.assert_called_once_with(
            "BAAI/bge-m3", device="cuda", local_files_only=True, trust_remote_code=False,
            model_kwargs={"dtype": "torch.float16"})

    def test_explicit_device_and_fp16_on_cpu_falls_back_float32(self):
        embed, factory, model, _ = self.build(env={"EMBEDDING_DEVICE": "cpu", "EMBEDDING_DTYPE": "fp16"})
        factory.assert_called_once_with(
            "BAAI/bge-m3", device="cpu", local_files_only=True, trust_remote_code=False,
            model_kwargs={"dtype": "torch.float32"})

    def test_explicit_cuda_and_half_aliases_use_float16(self):
        for dtype in ("fp16", "half", "float16", "16", "FLOAT16"):
            with self.subTest(dtype=dtype):
                embed, factory, model, _ = self.build(env={"EMBEDDING_DEVICE": "cuda", "EMBEDDING_DTYPE": dtype},
                                                      torch=FakeTorch(cuda_available=False))
                factory.assert_called_once_with(
                    "BAAI/bge-m3", device="cuda", local_files_only=True, trust_remote_code=False,
                    model_kwargs={"dtype": "torch.float16"})

    def test_none_and_empty_device_treated_as_auto(self):
        for device in ("", "none", "none "):
            with self.subTest(device=device):
                _, factory, _, _ = self.build(
                    env={"EMBEDDING_DEVICE": device}, torch=FakeTorch(cuda_available=True))
                self.assertEqual(factory.call_args.kwargs["device"], "cuda")

    def test_unknown_dtype_is_float32(self):
        _, factory, _, _ = self.build(env={"EMBEDDING_DEVICE": "cuda", "EMBEDDING_DTYPE": "bfloat16"})
        self.assertEqual(factory.call_args.kwargs["model_kwargs"], {"dtype": "torch.float32"})

    def test_explicit_model_name_wins(self):
        torch_module, model = FakeTorch(), FakeModel()
        factory = Mock(return_value=model)
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "/env"}, clear=True), \
                patch.dict(sys.modules, {"torch": torch_module,
                                         "sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            pipeline_index.build_embed_query("  /local/model  ")
        factory.assert_called_once()
        self.assertEqual(factory.call_args.args[0], "/local/model")

    def test_max_seq_length_failure_is_ignored(self):
        class BrokenSeq(FakeModel):
            def __init__(self):
                self.rows = [[0.5, 0.25]]
                self.encode_calls = []

            @property
            def max_seq_length(self):
                return 512

            @max_seq_length.setter
            def max_seq_length(self, value):
                raise RuntimeError("read-only")

        factory = Mock(return_value=BrokenSeq())
        with patch.dict(os.environ, {}, clear=True), \
                patch.dict(sys.modules, {"torch": FakeTorch(),
                                         "sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            embed = pipeline_index.build_embed_query()
        self.assertTrue(callable(embed))

    def test_load_failure_is_index_not_ready(self):
        for error in (ImportError("no st"), OSError("no weights"), RuntimeError("bad"),
                      ValueError("bad value"), TypeError("bad type")):
            with self.subTest(error=error):
                factory = Mock(side_effect=error)
                with patch.dict(os.environ, {}, clear=True), \
                        patch.dict(sys.modules, {"torch": FakeTorch(),
                                                 "sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
                    with self.assertRaises(IndexNotReadyError) as raised:
                        pipeline_index.build_embed_query()
                self.assertIn("Could not load local embedding model", str(raised.exception))
                self.assertIs(raised.exception.__cause__, error)

    def test_missing_dependency_is_index_not_ready(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.dict(sys.modules, {"torch": FakeTorch(), "sentence_transformers": None}):
            with self.assertRaises(IndexNotReadyError) as raised:
                pipeline_index.build_embed_query()
        self.assertIsInstance(raised.exception.__cause__, ImportError)

    def test_missing_torch_is_index_not_ready(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(IndexNotReadyError) as raised:
                pipeline_index.build_embed_query()
        self.assertIsInstance(raised.exception.__cause__, ImportError)

    def test_encode_output_validation(self):
        bad_rows = ([], [FakeRow([])], [FakeRow([math.nan, 0.1])], [FakeRow([0.1, math.inf])],
                    [FakeRow([0.1, -math.inf])])
        for rows in bad_rows:
            with self.subTest(rows=rows):
                model = FakeModel(rows=rows)
                factory = Mock(return_value=model)
                with patch.dict(os.environ, {}, clear=True), \
                        patch.dict(sys.modules, {"torch": FakeTorch(),
                                                 "sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
                    embed = pipeline_index.build_embed_query()
                    with self.assertRaises(ValueError):
                        embed("q")

    def test_encode_casts_to_float32_list(self):
        rows = [[1, 2]]
        model = FakeModel(rows=rows)
        factory = Mock(return_value=model)
        with patch.dict(os.environ, {}, clear=True), \
                patch.dict(sys.modules, {"torch": FakeTorch(),
                                         "sentence_transformers": SimpleNamespace(SentenceTransformer=factory)}):
            embed = pipeline_index.build_embed_query()
            values = embed("q")
        self.assertEqual(values, [1.0, 2.0])
        self.assertTrue(all(type(v) is float for v in values))


class OpenPipelineIndexTests(unittest.TestCase):
    def setUp(self):
        self.collection = Mock()
        self.chunks = [Chunk("a", "Học phí IT007"), Chunk("b", "Học bổng CS116")]
        self.reranker = Mock()
        self.embed = Mock(return_value=[0.1, 0.2])
        self.payload = valid_payload(("a", "b"), bm25=FakeBM25([1.0, 2.0]))

    def test_defaults_use_pipeline_paths_and_collection(self):
        with TemporaryDirectory() as tmp:
            bm25_path = write_payload(Path(tmp) / "bm25_index.pkl", self.payload)
            with patch.dict(os.environ, {}, clear=True), \
                    patch("app.pipeline_index.open_collection", return_value=self.collection) as open_collection, \
                    patch("app.pipeline_index.load_chunks", return_value=self.chunks) as load_chunks, \
                    patch("app.pipeline_index.BGEReranker", return_value=self.reranker) as reranker_cls:
                result = pipeline_index.open_pipeline_index(
                    bm25_path=bm25_path, embed_query=self.embed)
        self.assertIsInstance(result, Retriever)
        self.assertEqual(pipeline_index.DEFAULT_VECTOR_DIR, config.VECTOR_STORE_DIR / "chroma")
        self.assertEqual(pipeline_index.DEFAULT_BM25_PATH, config.BM25_INDEX_PATH)
        open_collection.assert_called_once_with(config.VECTOR_STORE_DIR / "chroma", "uit_rag")
        load_chunks.assert_called_once_with(self.collection)
        reranker_cls.assert_called_once_with(RERANKER_MODEL)

    def test_explicit_options_and_env_collection(self):
        with TemporaryDirectory() as tmp:
            vector_dir = Path(tmp) / "vec"
            bm25_path = write_payload(Path(tmp) / "bm25.pkl", self.payload)
            with patch.dict(os.environ, {"COLLECTION_NAME": "custom_col"}, clear=True), \
                    patch("app.pipeline_index.open_collection", return_value=self.collection) as open_collection, \
                    patch("app.pipeline_index.load_chunks", return_value=self.chunks), \
                    patch("app.pipeline_index.BGEReranker", return_value=self.reranker) as reranker_cls:
                result = pipeline_index.open_pipeline_index(
                    vector_dir=str(vector_dir), bm25_path=str(bm25_path), embed_query=self.embed,
                    reranker_model="local/reranker", min_score=0.25)
        open_collection.assert_called_once_with(vector_dir, "custom_col")
        reranker_cls.assert_called_once_with("local/reranker")
        self.assertEqual(result._min_score, 0.25)

    def test_missing_paths_raise_and_create_nothing(self):
        with TemporaryDirectory() as tmp:
            missing_chroma = Path(tmp) / "nope" / "chroma"
            missing_bm25 = Path(tmp) / "nope" / "bm25_index.pkl"
            with patch("app.pipeline_index.BGEReranker", return_value=self.reranker):
                with self.assertRaises(IndexNotReadyError):
                    pipeline_index.open_pipeline_index(
                        vector_dir=missing_chroma, bm25_path=missing_bm25, embed_query=self.embed)
                with self.assertRaises(IndexNotReadyError):
                    pipeline_index.open_pipeline_index(
                        vector_dir=missing_chroma, bm25_path=missing_bm25, embed_query=self.embed)
            self.assertFalse(missing_chroma.exists())
            self.assertFalse(missing_bm25.exists())
            self.assertFalse((Path(tmp) / "nope").exists())

    def test_missing_bm25_after_collection_open_raises(self):
        with TemporaryDirectory() as tmp, \
                patch("app.pipeline_index.open_collection", return_value=self.collection), \
                patch("app.pipeline_index.load_chunks", return_value=self.chunks), \
                patch("app.pipeline_index.BGEReranker", return_value=self.reranker):
            missing = Path(tmp) / "bm25.pkl"
            with self.assertRaises(IndexNotReadyError):
                pipeline_index.open_pipeline_index(bm25_path=missing, embed_query=self.embed)
            self.assertFalse(missing.exists())

    def test_builds_embed_query_when_not_injected(self):
        with TemporaryDirectory() as tmp:
            bm25_path = write_payload(Path(tmp) / "bm25.pkl", self.payload)
            with patch("app.pipeline_index.open_collection", return_value=self.collection), \
                    patch("app.pipeline_index.load_chunks", return_value=self.chunks), \
                    patch("app.pipeline_index.BGEReranker", return_value=self.reranker), \
                    patch("app.pipeline_index.build_embed_query", return_value=self.embed) as build:
                pipeline_index.open_pipeline_index(bm25_path=bm25_path, embedding_model="/m")
        build.assert_called_once_with("/m")

    def test_end_to_end_rrf_and_rerank_through_fake_collection(self):
        collection = Mock()
        collection.count.return_value = 2
        collection.get.return_value = {
            "ids": ["a", "b"], "documents": ["Học phí IT007", "Học bổng CS116"],
            "metadatas": [{"status": "active"}, {"status": "active"}]}
        collection.query.return_value = {
            "ids": [["a", "b"]], "documents": [["Học phí IT007", "Học bổng CS116"]],
            "metadatas": [[{"status": "active"}, {"status": "active"}]]}
        reranker = Mock()
        reranker.score.return_value = [1.0, 2.0]
        with TemporaryDirectory() as tmp:
            bm25_path = write_payload(Path(tmp) / "bm25.pkl", valid_payload(("a", "b"), bm25=FakeBM25([0.5, 0.25])))
            with patch("app.pipeline_index.open_collection", return_value=collection), \
                    patch("app.pipeline_index.BGEReranker", return_value=reranker):
                search = pipeline_index.open_pipeline_index(
                    bm25_path=bm25_path, embed_query=Mock(return_value=[0.1, 0.2]))
                hits = search.retrieve("IT007")
        self.assertEqual([hit.chunk.chunk_id for hit in hits], ["b", "a"])
        self.assertAlmostEqual(hits[0].rrf_score, 2 / 62)
        self.assertAlmostEqual(hits[1].rrf_score, 2 / 61)
        reranker.score.assert_called_once_with([("it007", "Học phí IT007"), ("it007", "Học bổng CS116")])


class FromPipelineIndexTests(unittest.TestCase):
    def test_classmethod_delegates(self):
        retriever = Mock()
        embed = Mock(return_value=[0.1])
        with patch("app.pipeline_index.open_pipeline_index", return_value=retriever) as open_index:
            result = Retriever.from_pipeline_index(embed_query=embed, bm25_path="/tmp/x", min_score=0.2)
        self.assertIs(result, retriever)
        open_index.assert_called_once_with(embed_query=embed, bm25_path="/tmp/x", min_score=0.2)

    def test_classmethod_defaults_embed_query_none(self):
        with patch("app.pipeline_index.open_pipeline_index", return_value=Mock()) as open_index:
            Retriever.from_pipeline_index()
        open_index.assert_called_once_with(embed_query=None)

    def test_real_end_to_end_uses_fake_payload_and_collection(self):
        collection = Mock()
        collection.count.return_value = 1
        collection.get.return_value = {"ids": ["a"], "documents": ["Quy chế IT007"],
                                       "metadatas": [{"status": "active"}]}
        collection.query.return_value = {"ids": [["a"]], "documents": [["Quy chế IT007"]],
                                         "metadatas": [[{"status": "active"}]]}
        reranker = Mock()
        reranker.score.side_effect = lambda pairs: [1.0] * len(pairs)
        with TemporaryDirectory() as tmp:
            bm25_path = write_payload(Path(tmp) / "bm25.pkl", valid_payload(("a",), bm25=FakeBM25([3.0])))
            with patch("app.pipeline_index.open_collection", return_value=collection), \
                    patch("app.pipeline_index.BGEReranker", return_value=reranker):
                retriever = Retriever.from_pipeline_index(
                    embed_query=lambda _: [0.1], bm25_path=bm25_path)
                hits = retriever.retrieve("IT007")
        self.assertEqual([hit.chunk.chunk_id for hit in hits], ["a"])
        self.assertAlmostEqual(hits[0].rrf_score, 2 / 61)


if __name__ == "__main__":
    unittest.main()
