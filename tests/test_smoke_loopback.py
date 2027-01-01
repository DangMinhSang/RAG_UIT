"""Tests for the loopback smoke script (synthetic offline mode and env check)."""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "smoke_loopback.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("smoke_loopback", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_artifacts(root: Path) -> dict[str, Path]:
    vector_dir = root / "data" / "vector_store" / "chroma"
    vector_dir.mkdir(parents=True)
    bm25 = root / "data" / "bm25_index.pkl"
    bm25.write_bytes(b"fixture")
    embedding_dir = root / "models" / "bge-m3"
    embedding_dir.mkdir(parents=True)
    reranker_dir = root / "models" / "reranker"
    reranker_dir.mkdir(parents=True)
    return {
        "vector_dir": vector_dir,
        "bm25_path": bm25,
        "embedding_dir": embedding_dir,
        "reranker_dir": reranker_dir,
    }


def _ready_env(artifacts: dict[str, Path]) -> dict[str, str]:
    return {
        "EMBEDDING_MODEL": str(artifacts["embedding_dir"]),
        "RAG_UIT_EMBEDDING_MODEL": str(artifacts["embedding_dir"]),
        "RAG_UIT_RERANKER_MODEL": str(artifacts["reranker_dir"]),
        "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
        "LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct",
    }


class CheckEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.smoke = _load_script()

    def test_missing_artifacts_report_blocked_without_secrets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_env = {
                "LLM_API_KEY": "supersecret",
                "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
                "EMBEDDING_MODEL": str(root / "no-model"),
                "RAG_UIT_EMBEDDING_MODEL": "",
            }
            with patch.object(self.smoke.shared_config, "VECTOR_STORE_DIR", root / "vector_store"), \
                    patch.object(self.smoke.shared_config, "BM25_INDEX_PATH", root / "bm25_index.pkl"):
                report = self.smoke.check_environment(missing_env)

        self.assertFalse(report["ready"])
        self.assertIn("vector_dir_missing", report["blocked"])
        self.assertIn("bm25_missing", report["blocked"])
        self.assertIn("embedding_missing", report["blocked"])
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("supersecret", serialized)
        self.assertNotIn("LLM_API_KEY", serialized)
        self.assertEqual(set(report["blocked"]), {
            "vector_dir_missing", "bm25_missing", "embedding_missing",
            "chromadb_missing", "rank_bm25_missing",
        })

    def test_ready_setup_is_detected_from_local_paths(self):
        with TemporaryDirectory() as tmp:
            artifacts = _write_fake_artifacts(Path(tmp))
            env = _ready_env(artifacts)
            with patch.object(self.smoke.shared_config, "VECTOR_STORE_DIR", artifacts["vector_dir"].parent), \
                    patch.object(self.smoke.shared_config, "BM25_INDEX_PATH", artifacts["bm25_path"]), \
                    patch.object(self.smoke, "_installed", lambda name: True):
                report = self.smoke.check_environment(env)

        self.assertTrue(report["ready"], report)
        self.assertEqual(report["blocked"], [])
        self.assertTrue(report["vector_dir"]["exists"])
        self.assertTrue(report["bm25"]["exists"])
        self.assertTrue(report["embedding"]["available"])
        self.assertTrue(report["reranker"]["available"])
        self.assertTrue(report["llm"]["loopback_ok"])
        self.assertTrue(report["deps"]["chromadb_installed"])
        self.assertTrue(report["deps"]["rank_bm25_installed"])

    def test_non_loopback_llm_url_is_blocked(self):
        with TemporaryDirectory() as tmp:
            artifacts = _write_fake_artifacts(Path(tmp))
            env = _ready_env(artifacts)
            env["LLM_BASE_URL"] = "https://api.example.com/v1"
            with patch.object(self.smoke.shared_config, "VECTOR_STORE_DIR", artifacts["vector_dir"].parent), \
                    patch.object(self.smoke.shared_config, "BM25_INDEX_PATH", artifacts["bm25_path"]), \
                    patch.object(self.smoke, "_installed", lambda name: True):
                report = self.smoke.check_environment(env)

        self.assertFalse(report["ready"])
        self.assertIn("llm_loopback_required", report["blocked"])
        self.assertFalse(report["llm"]["loopback_ok"])


class OfflineSmokeTests(unittest.TestCase):
    def setUp(self):
        self.smoke = _load_script()

    def test_offline_loopback_round_trip_with_proxy_poisoning(self):
        poison = {
            "HTTP_PROXY": "http://127.0.0.1:1",
            "HTTPS_PROXY": "http://127.0.0.1:1",
            "ALL_PROXY": "http://127.0.0.1:1",
            "http_proxy": "http://127.0.0.1:1",
            "https_proxy": "http://127.0.0.1:1",
            "all_proxy": "http://127.0.0.1:1",
        }
        with patch.dict(os.environ, poison, clear=False), \
                patch.dict(os.environ, {"LLM_API_KEY": "supersecret"}, clear=False):
            try:
                report = self.smoke.run_offline()
            except OSError as exc:
                self.skipTest(f"loopback socket unavailable: {exc}")

        self.assertTrue(report["ok"], report)
        self.assertEqual(report["mode"], "offline")
        self.assertIn("24", report["answer"])
        self.assertEqual(len(report["citations"]), 1)
        citation = report["citations"][0]
        self.assertEqual(citation["title"], "Quy chế đào tạo cập nhật năm 2026")
        self.assertEqual(citation["source_url"], "https://daa.uit.edu.vn/sites/daa/files/mock-quy-che-dao-tao-2026.pdf")
        self.assertTrue(citation["excerpt"])
        self.assertTrue(report["llm_endpoint_loopback"])
        requests = report["server_requests"]
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertTrue(request["path"].endswith("/v1/chat/completions"))
        self.assertEqual(request["model"], "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(request["temperature"], 0.0)
        self.assertEqual([m["role"] for m in request["messages"]], ["system", "user"])
        self.assertIn("24 tín chỉ", request["messages"][1]["content"])
        self.assertIsNone(request["authorization"])
        self.assertFalse(request["has_authorization"])
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("supersecret", serialized)
        self.assertNotIn("LLM_API_KEY", serialized)

    def test_stub_server_rejects_unknown_paths(self):
        server = self.smoke._start_stub_server()
        try:
            status, body = self.smoke._http_get(server["base_url"] + "/nope")
        finally:
            server["shutdown"]()
        self.assertEqual(status, 404)

    def test_cli_offline_exits_zero_and_prints_json(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "HTTP_", "HTTPS_", "ALL_", "http_", "https_", "all_"))}
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--offline"],
            cwd=str(ROOT), env=env, capture_output=True, timeout=120,
            encoding="utf-8", errors="replace",
        )
        if completed.returncode not in (0, 1):
            self.fail(completed.stderr)
        if completed.returncode == 1 and "socket" in completed.stderr.lower():
            self.skipTest(completed.stderr)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertTrue(report["ok"])
        self.assertEqual(report["mode"], "offline")

    def test_cli_check_exits_zero_even_when_blocked(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        env["LLM_API_KEY"] = "supersecret"
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--check"],
            cwd=str(ROOT), env=env, capture_output=True, timeout=120,
            encoding="utf-8", errors="replace",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["mode"], "check")
        self.assertNotIn("supersecret", completed.stdout)


if __name__ == "__main__":
    unittest.main()
