"""Compatibility checks for the merged offline pipeline and retrieval API."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from shared.schema import Chunk


def strict_payload(**overrides):
    payload = {
        "chunk_id": "a" * 24,
        "text": "Nội dung quy chế.",
        "source_type": "web",
        "source_url": "https://uit.edu.vn/quy-che",
        "title": "Quy chế",
        "published_date": "2025-01-01",
        "category": "Quy chế - Văn bản",
        "metadata": {"doc_id": "doc-1", "chunk_index": 0},
    }
    payload.update(overrides)
    return payload


class ChunkBridgeTests(unittest.TestCase):
    def test_main_positional_construction_and_replace_stay_lenient(self):
        chunk = Chunk("a", "text", "current", "2026-01-01", {"k": "v"})
        self.assertEqual(chunk.status, "current")
        self.assertEqual(chunk.metadata, {"k": "v"})
        replaced = dataclasses.replace(chunk, text="other")
        self.assertEqual(replaced.text, "other")
        self.assertEqual(replaced.published_date, "2026-01-01")

    def test_strict_model_validate_returns_chunk_and_exact_dump(self):
        payload = strict_payload()
        chunk = Chunk.model_validate(payload)
        self.assertIsInstance(chunk, Chunk)
        self.assertEqual(chunk.chunk_id, payload["chunk_id"])
        self.assertEqual(chunk.source_type, "web")
        self.assertEqual(chunk.source_url, payload["source_url"])
        self.assertEqual(chunk.title, payload["title"])
        self.assertEqual(chunk.category, payload["category"])
        self.assertEqual(chunk.metadata, payload["metadata"])
        self.assertEqual(list(chunk.model_dump()), list(payload))
        self.assertEqual(chunk.model_dump(), payload)

    def test_strict_model_validate_normalizes_nfc(self):
        chunk = Chunk.model_validate(
            strict_payload(
                text="Tiê\u0301ng Viê\u0323t",
                title="Quy che\u0302\u0301",
                category="Va\u0306n ba\u0309n",
            )
        )
        self.assertEqual(chunk.text, "Tiếng Việt")
        self.assertEqual(chunk.title, "Quy chế")
        self.assertEqual(chunk.category, "Văn bản")

    def test_strict_model_validate_rejects_contract_violations(self):
        bad_payloads = (
            strict_payload(chunk_id="short"),
            strict_payload(chunk_id="A" * 24),
            strict_payload(text=""),
            strict_payload(source_type="forum"),
            strict_payload(source_url="ftp://uit.edu.vn/x"),
            strict_payload(source_url="https://"),
            strict_payload(title=""),
            strict_payload(published_date="2026-02-30"),
            strict_payload(metadata={"bad": float("nan")}),
            strict_payload(extra="forbidden"),
            {k: v for k, v in strict_payload().items() if k != "title"},
        )
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    Chunk.model_validate(payload)

    def test_strict_keyword_construction_validates_and_uses_defaults(self):
        chunk = Chunk(
            chunk_id="b" * 24,
            text="Nội dung",
            source_type="pdf",
            source_url="https://uit.edu.vn/a.pdf",
            title="Tài liệu",
        )
        self.assertEqual(chunk.published_date, "")
        self.assertEqual(chunk.category, "")
        self.assertEqual(chunk.metadata, {})
        with self.assertRaises(ValidationError):
            Chunk(
                chunk_id="short",
                text="Nội dung",
                source_type="pdf",
                source_url="https://uit.edu.vn/a.pdf",
                title="Tài liệu",
            )


class ConfigBridgeTests(unittest.TestCase):
    def test_main_and_pipeline_config_symbols_coexist(self):
        from shared import config

        self.assertEqual(config.PROJECT_ROOT, config.ROOT_DIR)
        self.assertEqual(config.DATA_DIR, config.ROOT_DIR / "data")
        self.assertEqual(config.DEFAULT_INDEX_PATH, config.DATA_DIR / "chroma")
        self.assertEqual(config.get_collection_name(), "uit_rag")
        self.assertEqual(config.get_chunk_max_tokens(), 600)
        self.assertIsInstance(config.describe(), dict)

    def test_load_llm_config_still_ignores_ambient_llm_env_when_mapping_given(self):
        from shared.config import DEFAULT_LLM_MODEL, load_llm_config

        self.assertEqual(load_llm_config({}).model, DEFAULT_LLM_MODEL)


class PipelineModuleBridgeTests(unittest.TestCase):
    def test_main_and_pipeline_apis_are_available(self):
        from data_pipeline import build_index, chunking

        for name in (
            "ChunkingConfig",
            "load_chunks",
            "load_jsonl_records",
            "records_to_chunks",
            "split_chunk",
            "split_text",
            "build_chunks",
            "write_chunks",
            "tokenize_vi",
        ):
            module = chunking if hasattr(chunking, name) else build_index
            self.assertTrue(hasattr(module, name), name)
        for name in (
            "DEFAULT_INDEX_PATH",
            "DEFAULT_COLLECTION_NAME",
            "MOCK_CHUNKS_PATH",
            "build_index",
            "build_chroma_index",
            "prepare_index_records",
            "load_index_chunks",
            "to_index_records",
            "validate_chunks",
            "build_dense",
            "build_bm25",
        ):
            self.assertTrue(hasattr(build_index, name), name)

    def test_pipeline_validator_accepts_strict_model_dump(self):
        from data_pipeline import validate_chunks

        chunk = Chunk.model_validate(strict_payload())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.jsonl"
            path.write_text(
                json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            chunks, report = validate_chunks.validate_all(path)
        self.assertTrue(report["ok"], report)
        self.assertEqual([c.chunk_id for c in chunks], [chunk.chunk_id])


if __name__ == "__main__":
    unittest.main()
