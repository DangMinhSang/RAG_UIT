import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import data_pipeline
from data_pipeline import build_index as module
from shared.schema import Chunk


def chunk(chunk_id="c1", text="Noi dung", status="active", published_date=None, metadata=None):
    return Chunk(chunk_id, text, status, published_date, metadata or {})


def fake_chroma(errors=None):
    collection = Mock()
    client = Mock()
    client.create_collection.return_value = collection
    namespace = types.ModuleType("chromadb")
    namespace.PersistentClient = Mock(return_value=client)
    if errors is not None:
        namespace.errors = errors
    return namespace, client, collection


class ValidationTests(unittest.TestCase):
    def test_valid_chunks_pass(self):
        module.validate_chunks([
            chunk("a", status="active", published_date="2026-01-01",
                  metadata={"effective_year": "2026", "title": "T"}),
            chunk("b", status="archived", metadata={"effective_year": 2024}),
            chunk("c", status="superseded"),
        ])

    def test_empty_and_non_sequence_rejected(self):
        for value in ([], (), "abc", 42):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    module.validate_chunks(value)

    def test_duplicate_chunk_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
            module.validate_chunks([chunk("a"), chunk("a", text="Khac")])

    def test_blank_or_missing_chunk_id_rejected(self):
        for bad in ("", "   ", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    module.validate_chunks([chunk(bad)])

    def test_blank_text_rejected(self):
        for bad in ("", "  \n\t", None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "text"):
                    module.validate_chunks([chunk("a", text=bad)])

    def test_status_must_be_indexable(self):
        for bad in ("unknown", None, []):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "status"):
                    module.validate_chunks([chunk("a", status=bad)])

    def test_invalid_status_diagnostics_omit_source_data(self):
        record_id = "private-record-id"
        value = "private-status-value"
        for status, metadata, field in (
            (value, {}, "status"),
            ("archived", {"status": value}, "metadata.status"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as caught:
                    module.validate_chunks([chunk(record_id, status=status, metadata=metadata)])
                message = str(caught.exception)
                self.assertIn(f"chunk 0: {field}", message)
                self.assertIn("str", message)
                self.assertNotIn(record_id, message)
                self.assertNotIn(value, message)

    def test_published_date_must_be_strict_iso_date(self):
        for bad in ("2026-1-1", "01-01-2026", "2026/01/01", "2026-02-30", "2026-13-01",
                    "2026-01-01T00:00:00", " 2026-01-01", 20260101, ""):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
                    module.validate_chunks([chunk("a", published_date=bad)])

    def test_metadata_published_date_must_also_be_valid(self):
        with self.assertRaisesRegex(ValueError, "published_date"):
            module.validate_chunks([chunk("a", metadata={"published_date": "2026-2-3"})])

    def test_effective_year_range_and_type(self):
        for bad in (1899, 2100, "1899", "2100", "abc", "2026.5", 2026.5, True, "", "  "):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "effective_year"):
                    module.validate_chunks([chunk("a", metadata={"effective_year": bad})])

    def test_effective_year_accepts_int_and_digit_string(self):
        module.validate_chunks([chunk("a", metadata={"effective_year": 1900})])
        module.validate_chunks([chunk("a", metadata={"effective_year": "2099"})])

    def test_validation_rejects_non_chunk_elements(self):
        for bad in (None, {"chunk_id": "bad", "text": "text"}, object()):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, r"chunk 1.*Chunk"):
                    module.validate_chunks(iter([chunk("a"), bad]))

    def test_non_finite_metadata_rejected_at_any_depth(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            for metadata in ({"score": value}, {"nested": [{"score": value}]}):
                with self.subTest(metadata=metadata):
                    with self.assertRaisesRegex(ValueError, r"metadata.*score.*finite"):
                        module.validate_chunks([chunk(metadata=metadata)])

    def test_invalid_metadata_keys_and_values_rejected(self):
        for metadata in ({1: "bad"}, {" ": "bad"}, {"nested": {1: "bad"}},
                         {"nested": [object()]}):
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(ValueError, "metadata"):
                    module.validate_chunks([chunk(metadata=metadata)])

    def test_circular_metadata_rejected(self):
        metadata = {}
        metadata["self"] = metadata
        with self.assertRaisesRegex(ValueError, r"metadata.*circular"):
            module.validate_chunks([chunk(metadata=metadata)])

    def test_metadata_must_be_mapping(self):
        with self.assertRaisesRegex(ValueError, "metadata"):
            module.validate_chunks([Chunk("a", "text", "active", None, ["bad"])])


class RecordTests(unittest.TestCase):
    def test_records_preserve_order_and_scalars(self):
        chunks = [
            chunk("b", "Noi dung B", "active", "2026-05-01",
                  {"title": "Tieu de", "source_name": "UIT", "source_type": "page",
                   "source_url": "https://example.edu.vn/a", "authority_level": 1,
                   "author_name": "Phong Dao Tao", "author_role": "admin"}),
            chunk("a", "Noi dung A", "archived", None, {"title": "Khac"}),
        ]
        ids, documents, metadatas = module.to_index_records(chunks)
        self.assertEqual(ids, ["b", "a"])
        self.assertEqual(documents, ["Noi dung B", "Noi dung A"])
        self.assertEqual(metadatas[0], {
            "title": "Tieu de", "source_name": "UIT", "source_type": "page",
            "source_url": "https://example.edu.vn/a", "authority_level": 1,
            "author_name": "Phong Dao Tao", "author_role": "admin",
            "status": "active", "published_date": "2026-05-01",
        })
        self.assertEqual(metadatas[1], {"title": "Khac", "status": "archived"})

    def test_metadata_has_no_none_and_serializes_nested_values(self):
        meta = {
            "title": "T", "empty": None, "nested": {"b": 2, "a": "x"},
            "tags": ["hoc phi", "hoc bong"], "maybe": None,
            "effective_year": "2025", "flag": True, "ratio": 1.5,
        }
        _, _, metadatas = module.to_index_records([chunk("a", metadata=meta)])
        out = metadatas[0]
        self.assertNotIn("empty", out)
        self.assertNotIn("maybe", out)
        self.assertNotIn(None, out.values())
        self.assertEqual(out["effective_year"], 2025)
        self.assertIsInstance(out["effective_year"], int)
        self.assertEqual(out["nested"], '{"a": "x", "b": 2}')
        self.assertEqual(out["tags"], '["hoc phi", "hoc bong"]')
        self.assertIs(out["flag"], True)
        self.assertEqual(out["ratio"], 1.5)

    def test_more_restrictive_status_wins_but_top_level_date_takes_precedence(self):
        _, _, metadatas = module.to_index_records([
            chunk("a", "text", "archived", "2026-01-02",
                  {"status": "superseded", "published_date": "2020-01-01"})
        ])
        self.assertEqual(metadatas[0]["status"], "superseded")
        self.assertEqual(metadatas[0]["published_date"], "2026-01-02")

    def test_default_or_blank_status_does_not_override_nested_superseded(self):
        for status in ("active", " "):
            with self.subTest(status=status):
                _, _, metadatas = module.to_index_records([
                    chunk("a", status=status, metadata={"status": "superseded"})
                ])
                self.assertEqual(metadatas, [{"status": "superseded"}])

    def test_legacy_status_serializes_as_active(self):
        chunks = [chunk("a", status="current")]
        module.validate_chunks(chunks)
        _, _, metadatas = module.to_index_records(chunks)
        self.assertEqual(metadatas, [{"status": "active"}])
        self.assertEqual(chunks[0].status, "current")

    def test_conversion_rejects_non_chunk_elements(self):
        with self.assertRaisesRegex(ValueError, r"chunk 1.*Chunk"):
            module.to_index_records([chunk("a"), "bad"])

    def test_extra_top_level_fields_not_leaked(self):
        _, _, metadatas = module.to_index_records([chunk("a", "text")])
        self.assertEqual(set(metadatas[0]), {"status"})

    def test_alias(self):
        self.assertIs(module.prepare_index_records, module.to_index_records)
        self.assertIs(module.build_chroma_index, module.build_index)


class EmbeddingTests(unittest.TestCase):
    def test_embedding_count_mismatch_rejected(self):
        chroma, client, _ = fake_chroma()
        with patch.dict(sys.modules, {"chromadb": chroma}):
            with self.assertRaisesRegex(ValueError, "vectors for"):
                module.build_index([chunk("a"), chunk("b")],
                                   lambda texts: [[0.1, 0.2]], path=Path("index"))
        client.create_collection.assert_not_called()

    def test_embedding_non_finite_and_empty_rejected(self):
        cases = [
            ([[float("nan")]], "non-finite"),
            ([[float("inf")]], "non-finite"),
            ([[]], "empty"),
            ([["x", "y"]], "non-numeric"),
            ([[None]], "non-numeric"),
        ]
        for vectors, message in cases:
            with self.subTest(vectors=vectors):
                chroma, client, _ = fake_chroma()
                with patch.dict(sys.modules, {"chromadb": chroma}):
                    with self.assertRaisesRegex(ValueError, message):
                        module.build_index([chunk("a")], lambda texts, v=vectors: v,
                                           path=Path("index"))
                client.create_collection.assert_not_called()

    def test_embedding_dimension_mismatch_within_and_across_batches(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            module.build_index([chunk("a"), chunk("b")],
                               lambda texts: [[0.1, 0.2], [0.1]])
        chroma, client, _ = fake_chroma()
        with patch.dict(sys.modules, {"chromadb": chroma}):
            with self.assertRaisesRegex(ValueError, "same length"):
                module.build_index([chunk("a"), chunk("b")],
                                   lambda texts: [[0.1], [0.1, 0.2]], path=Path("index"))
        client.create_collection.assert_not_called()

    def test_embedding_string_or_non_sequence_rejected(self):
        for value in ("abc", None, 5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    module.build_index([chunk("a")], lambda texts, v=value: v)


class BuildIndexTests(unittest.TestCase):
    def test_batches_embedding_and_add_and_replaces_collection(self):
        chunks = [chunk(f"c{i}", f"text {i}", metadata={"title": f"T{i}"}) for i in range(5)]
        seen_batches = []

        def embed(texts):
            seen_batches.append(list(texts))
            return [[float(i), 1.0] for i, _ in enumerate(texts)]

        chroma, client, collection = fake_chroma()
        with patch.dict(sys.modules, {"chromadb": chroma}):
            count = module.build_index(chunks, embed, path=Path("some/index"),
                                       collection_name="my_collection", batch_size=2)

        self.assertEqual(count, 5)
        self.assertEqual(seen_batches, [["text 0", "text 1"], ["text 2", "text 3"], ["text 4"]])
        chroma.PersistentClient.assert_called_once_with(path=str(Path("some/index")))
        client.delete_collection.assert_called_once_with(name="my_collection")
        client.create_collection.assert_called_once_with(name="my_collection",
                                                         embedding_function=None)
        self.assertEqual(collection.add.call_count, 3)
        calls = [
            {"ids": ["c0", "c1"], "documents": ["text 0", "text 1"],
             "embeddings": [[0.0, 1.0], [1.0, 1.0]],
             "metadatas": [{"title": "T0", "status": "active"}, {"title": "T1", "status": "active"}]},
            {"ids": ["c2", "c3"], "documents": ["text 2", "text 3"],
             "embeddings": [[0.0, 1.0], [1.0, 1.0]],
             "metadatas": [{"title": "T2", "status": "active"}, {"title": "T3", "status": "active"}]},
            {"ids": ["c4"], "documents": ["text 4"],
             "embeddings": [[0.0, 1.0]],
             "metadatas": [{"title": "T4", "status": "active"}]},
        ]
        self.assertEqual([call.kwargs for call in collection.add.call_args_list], calls)

    def test_missing_collection_error_is_ignored(self):
        class NotFoundError(Exception):
            pass

        errors = types.SimpleNamespace(NotFoundError=NotFoundError)
        chroma, client, collection = fake_chroma(errors)
        client.delete_collection.side_effect = NotFoundError("missing")
        with patch.dict(sys.modules, {"chromadb": chroma}):
            count = module.build_index([chunk("a")], lambda texts: [[0.5]], path=Path("index"))
        self.assertEqual(count, 1)
        client.create_collection.assert_called_once_with(
            name=module.DEFAULT_COLLECTION_NAME, embedding_function=None)
        collection.add.assert_called_once()

    def test_other_delete_errors_are_reraised(self):
        class NotFoundError(Exception):
            pass

        class AccessDenied(Exception):
            pass

        errors = types.SimpleNamespace(NotFoundError=NotFoundError)
        chroma, client, collection = fake_chroma(errors)
        client.delete_collection.side_effect = AccessDenied("nope")
        with patch.dict(sys.modules, {"chromadb": chroma}):
            with self.assertRaises(AccessDenied):
                module.build_index([chunk("a")], lambda texts: [[0.5]], path=Path("index"))
        client.create_collection.assert_not_called()
        collection.add.assert_not_called()

    def test_default_names_and_paths(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(module.DEFAULT_INDEX_PATH, root / "data" / "chroma")
        self.assertEqual(module.DEFAULT_COLLECTION_NAME, "uit_chunks")
        self.assertEqual(module.MOCK_CHUNKS_PATH, root / "data" / "mock_chunks.jsonl")

    def test_invalid_batch_size_and_empty_chunks_rejected_before_chroma(self):
        chroma, client, _ = fake_chroma()
        with patch.dict(sys.modules, {"chromadb": chroma}):
            for bad in (0, -1, True, 1.5, "2"):
                with self.subTest(bad=bad):
                    with self.assertRaisesRegex(ValueError, "batch_size"):
                        module.build_index([chunk("a")], lambda texts: [[0.5]], batch_size=bad)
            with self.assertRaises(ValueError):
                module.build_index([], lambda texts: [])
        chroma.PersistentClient.assert_not_called()

    def test_generator_is_indexed_in_order(self):
        chroma, _, collection = fake_chroma()
        rows = (chunk(cid, text) for cid, text in [("b", "Beta"), ("a", "Alpha")])
        embed = Mock(return_value=[[0.5], [0.25]])
        with patch.dict(sys.modules, {"chromadb": chroma}):
            self.assertEqual(module.build_index(rows, embed), 2)
        embed.assert_called_once_with(["Beta", "Alpha"])
        self.assertEqual(collection.add.call_args.kwargs["ids"], ["b", "a"])

    def test_empty_generator_is_rejected_before_embedding_or_chroma(self):
        chroma, _, _ = fake_chroma()
        embed = Mock()
        with patch.dict(sys.modules, {"chromadb": chroma}):
            with self.assertRaisesRegex(ValueError, "empty"):
                module.build_index(iter(()), embed)
        embed.assert_not_called()
        chroma.PersistentClient.assert_not_called()

    def test_validation_failure_does_not_touch_embedding_or_chroma(self):
        chroma, _, _ = fake_chroma()
        embed = Mock()
        with patch.dict(sys.modules, {"chromadb": chroma}):
            for bad in (chunk("b", status="unknown"), chunk("b", metadata={"n": float("nan")}), {}):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        module.build_index(iter([chunk("a"), bad]), embed, batch_size=1)
        embed.assert_not_called()
        chroma.PersistentClient.assert_not_called()


class LoadChunksTests(unittest.TestCase):
    def test_load_index_chunks_delegates_to_chunking(self):
        expected = [chunk("a")]
        load_chunks = Mock(return_value=expected)
        fake = types.ModuleType("data_pipeline.chunking")
        fake.load_chunks = load_chunks
        with patch.dict(sys.modules, {"data_pipeline.chunking": fake}):
            with patch.object(data_pipeline, "chunking", fake, create=True):
                result = module.load_index_chunks(Path("x.jsonl"), chunking_config="cfg")
        self.assertIs(result, expected)
        load_chunks.assert_called_once_with(Path("x.jsonl"), config="cfg")

    def test_load_index_chunks_rejects_invalid_jsonl_rows(self):
        base = {"chunk_id": "a", "text": "text"}
        cases = [
            ([], "empty"),
            ([base, base], "Duplicate chunk_id"),
            ([dict(base, text=" ")], "text"),
            ([dict(base, status="draft")], "status"),
            ([dict(base, published_date="2026-02-30")], "published_date"),
            ([dict(base, metadata={"effective_year": 1899})], "effective_year"),
            ([dict(base, metadata={"scores": [float("inf")]})], "finite"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.jsonl"
            for records, message in cases:
                with self.subTest(message=message):
                    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        module.load_index_chunks(path)

    def test_load_mock_chunks_if_file_exists(self):
        path = module.MOCK_CHUNKS_PATH
        if not path.exists():
            self.skipTest(f"mock chunks file not present: {path}")
        chunks = module.load_index_chunks()
        self.assertTrue(chunks)
        module.validate_chunks(chunks)

    def test_missing_mock_chunks_file_raises(self):
        load_chunks = Mock(side_effect=FileNotFoundError("missing"))
        fake = types.ModuleType("data_pipeline.chunking")
        fake.load_chunks = load_chunks
        with patch.dict(sys.modules, {"data_pipeline.chunking": fake}):
            with patch.object(data_pipeline, "chunking", fake, create=True):
                with tempfile.TemporaryDirectory() as tmp:
                    missing = Path(tmp) / "missing.jsonl"
                    with self.assertRaises(FileNotFoundError):
                        module.load_index_chunks(missing)


class FlattenMetadataTests(unittest.TestCase):
    def _record(self, **metadata):
        return {
            "chunk_id": "a" * 24,
            "text": "Nội dung",
            "source_type": "pdf",
            "source_url": "https://daa.uit.edu.vn/qc.pdf",
            "title": "Quy chế",
            "published_date": "2026-09-01",
            "category": "",
            "metadata": {"content_hash": "abc", **metadata},
        }

    def test_flatten_keeps_status_and_normalizes_effective_year(self):
        flat = module.flatten_metadata(self._record(status="archived", effective_year="2024"))
        self.assertEqual(flat["status"], "archived")
        self.assertEqual(flat["effective_year"], 2024)
        self.assertIsInstance(flat["effective_year"], int)
        flat = module.flatten_metadata(self._record())
        self.assertEqual(flat["status"], "active")
        self.assertNotIn("effective_year", flat)

    def test_flatten_uses_top_level_status_when_metadata_missing(self):
        record = self._record()
        record["status"] = "superseded"
        self.assertEqual(module.flatten_metadata(record)["status"], "superseded")
        record = self._record(status="active")
        record["status"] = "superseded"
        self.assertEqual(module.flatten_metadata(record)["status"], "superseded")

    def test_flatten_never_infers_year_from_published_date(self):
        flat = module.flatten_metadata(self._record())
        self.assertNotIn("effective_year", flat)
        flat = module.flatten_metadata(self._record(effective_year=None))
        self.assertNotIn("effective_year", flat)

    def test_flatten_rejects_invalid_lifecycle_values_without_echoing_them(self):
        for metadata in (
            {"status": "private-status"},
            {"effective_year": 1899},
            {"effective_year": "private-year"},
            {"effective_year": True},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaises(ValueError) as caught:
                    module.flatten_metadata(self._record(**metadata))
                message = str(caught.exception)
                self.assertNotIn("private", message)
                self.assertNotIn("1899", message)

    def test_flatten_matches_metadata_for_indexed_chunk(self):
        chunks = [
            Chunk("a" * 24, "Nội dung", "archived", "2026-09-01",
                  {"status": "archived", "effective_year": "2024", "content_hash": "abc"},
                  source_type="pdf", source_url="https://daa.uit.edu.vn/qc.pdf",
                  title="Quy chế"),
        ]
        dumped = chunks[0].model_dump()
        flat = module.flatten_metadata(dumped)
        _, _, indexed = module.to_index_records(chunks)
        self.assertEqual(flat["source_type"], "pdf")
        self.assertEqual(flat["source_url"], "https://daa.uit.edu.vn/qc.pdf")
        self.assertEqual(flat["title"], "Quy chế")
        for key in ("status", "effective_year", "published_date"):
            self.assertEqual(flat[key], indexed[0][key], key)


if __name__ == "__main__":
    unittest.main()
