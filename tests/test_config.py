import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from shared.config import (
    DATA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_INDEX_PATH,
    DEFAULT_LLM_MODEL,
    DEFAULT_MOCK_CHUNKS_PATH,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    MAX_TEMPERATURE,
    RECOMMENDED_LLM_MODELS,
    RECOMMENDED_TEMPERATURES,
    ROOT_DIR,
    LLMConfig,
    load_llm_config,
)


class ConstantsTest(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(ROOT_DIR, Path(__file__).resolve().parents[1])
        self.assertEqual(DATA_DIR, ROOT_DIR / "data")
        self.assertEqual(DEFAULT_MOCK_CHUNKS_PATH, DATA_DIR / "mock_chunks.jsonl")
        self.assertEqual(DEFAULT_INDEX_PATH, DATA_DIR / "chroma")
        self.assertEqual(DEFAULT_COLLECTION, "uit_chunks")

    def test_llm_defaults(self):
        self.assertEqual(DEFAULT_LLM_MODEL, "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(
            RECOMMENDED_LLM_MODELS,
            ("Qwen/Qwen2.5-7B-Instruct", "AITeamVN/GRPO-VI-Qwen2-7B-RAG"),
        )
        self.assertEqual(DEFAULT_TEMPERATURE, 0.0)
        self.assertEqual(RECOMMENDED_TEMPERATURES, (0.0, 0.1))
        self.assertEqual(MAX_TEMPERATURE, 1.0)
        self.assertEqual(DEFAULT_TIMEOUT, 60.0)


class LoadLLMConfigTest(unittest.TestCase):
    def test_defaults_with_empty_env(self):
        config = load_llm_config({})
        self.assertIsNone(config.base_url)
        self.assertIsNone(config.api_key)
        self.assertEqual(config.model, DEFAULT_LLM_MODEL)
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.timeout, 60.0)
        self.assertIsNone(config.endpoint)

    def test_blank_and_whitespace_values_use_defaults(self):
        config = load_llm_config(
            {
                "LLM_BASE_URL": "   ",
                "LLM_MODEL": "  ",
                "LLM_API_KEY": "  ",
                "LLM_TEMPERATURE": " ",
                "LLM_TIMEOUT": "",
            }
        )
        self.assertIsNone(config.base_url)
        self.assertIsNone(config.api_key)
        self.assertEqual(config.model, DEFAULT_LLM_MODEL)
        self.assertEqual(config.temperature, 0.0)
        self.assertEqual(config.timeout, 60.0)

    def test_env_override(self):
        config = load_llm_config(
            {
                "LLM_BASE_URL": "  http://localhost:8000/v1/  ",
                "LLM_MODEL": "  AITeamVN/GRPO-VI-Qwen2-7B-RAG ",
                "LLM_API_KEY": " secret-key ",
                "LLM_TEMPERATURE": "0.1",
                "LLM_TIMEOUT": "30",
            }
        )
        self.assertEqual(config.base_url, "http://localhost:8000/v1/")
        self.assertEqual(config.model, "AITeamVN/GRPO-VI-Qwen2-7B-RAG")
        self.assertEqual(config.api_key, "secret-key")
        self.assertEqual(config.temperature, 0.1)
        self.assertEqual(config.timeout, 30.0)

    def test_uses_os_environ_when_env_is_none(self):
        environ = {
            "LLM_BASE_URL": "https://example.test/v1",
            "LLM_MODEL": "some/model",
            "LLM_TEMPERATURE": "0.1",
            "LLM_TIMEOUT": "12.5",
        }
        with patch.dict(os.environ, environ, clear=True):
            config = load_llm_config()
        self.assertEqual(config.base_url, "https://example.test/v1")
        self.assertEqual(config.model, "some/model")
        self.assertEqual(config.temperature, 0.1)
        self.assertEqual(config.timeout, 12.5)

    def test_ignores_process_env_when_mapping_given(self):
        with patch.dict(
            os.environ, {"LLM_BASE_URL": "http://bad", "LLM_TEMPERATURE": "2"}, clear=True
        ):
            config = load_llm_config({})
        self.assertIsNone(config.base_url)
        self.assertEqual(config.temperature, 0.0)

    def test_invalid_temperature(self):
        for raw in ("-0.1", "1.01", "2", "nan", "inf", "-inf", "abc"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    load_llm_config({"LLM_TEMPERATURE": raw})
                self.assertIn("LLM_TEMPERATURE", str(ctx.exception))

    def test_temperature_bounds_inclusive(self):
        self.assertEqual(load_llm_config({"LLM_TEMPERATURE": "0"}).temperature, 0.0)
        self.assertEqual(load_llm_config({"LLM_TEMPERATURE": "1.0"}).temperature, 1.0)

    def test_invalid_timeout(self):
        for raw in ("0", "-1", "-0.5", "nan", "inf", "-inf", "abc"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    load_llm_config({"LLM_TIMEOUT": raw})
                self.assertIn("LLM_TIMEOUT", str(ctx.exception))

    def test_invalid_base_url(self):
        for raw in (
            "localhost:8000",
            "ftp://example.test",
            "http://",
            "not a url",
            "/v1",
            "https://exa mple.test",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    load_llm_config({"LLM_BASE_URL": raw})
                self.assertIn("LLM_BASE_URL", str(ctx.exception))


class LLMConfigTest(unittest.TestCase):
    def test_api_key_hidden_in_repr(self):
        config = LLMConfig(
            base_url="http://localhost:8000/v1",
            model=DEFAULT_LLM_MODEL,
            api_key="super-secret-key",
        )
        rendered = repr(config)
        self.assertNotIn("super-secret-key", rendered)
        self.assertNotIn("api_key", rendered)
        self.assertIn(DEFAULT_LLM_MODEL, rendered)
        self.assertIn("http://localhost:8000/v1", rendered)

    def test_endpoint_normalization(self):
        cases = {
            "http://localhost:8000": "http://localhost:8000/chat/completions",
            "http://localhost:8000/": "http://localhost:8000/chat/completions",
            "http://localhost:8000/v1": "http://localhost:8000/v1/chat/completions",
            "http://localhost:8000/v1/": "http://localhost:8000/v1/chat/completions",
            "http://localhost:8000/v1/chat/completions": (
                "http://localhost:8000/v1/chat/completions"
            ),
            "http://localhost:8000/v1/chat/completions/": (
                "http://localhost:8000/v1/chat/completions"
            ),
        }
        for base_url, expected in cases.items():
            with self.subTest(base_url=base_url):
                config = LLMConfig(base_url=base_url, model=DEFAULT_LLM_MODEL)
                self.assertEqual(config.endpoint, expected)

    def test_endpoint_none_without_base_url(self):
        config = LLMConfig(base_url=None, model=DEFAULT_LLM_MODEL)
        self.assertIsNone(config.endpoint)

    def test_config_is_frozen(self):
        config = LLMConfig(base_url=None, model=DEFAULT_LLM_MODEL)
        with self.assertRaises(AttributeError):
            config.model = "other"  # type: ignore[misc]

    def test_direct_construction_validates(self):
        with self.assertRaises(ValueError):
            LLMConfig(base_url="ftp://x", model=DEFAULT_LLM_MODEL)
        with self.assertRaises(ValueError):
            LLMConfig(base_url=None, model=DEFAULT_LLM_MODEL, temperature=1.5)
        with self.assertRaises(ValueError):
            LLMConfig(base_url=None, model=DEFAULT_LLM_MODEL, timeout=0)


class NoDotEnvSideEffectTest(unittest.TestCase):
    def test_load_does_not_touch_dotenv(self):
        with TemporaryDirectory() as tmp:
            original_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                path = Path(tmp) / ".env"
                path.write_text("LLM_MODEL=from-dotenv\n", encoding="utf-8")
                before = path.read_bytes()

                with patch.dict(os.environ, {}, clear=True):
                    config = load_llm_config()

                config_explicit = load_llm_config({"LLM_MODEL": "explicit/model"})
                self.assertTrue(path.exists())
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(config.model, DEFAULT_LLM_MODEL)
                self.assertEqual(config_explicit.model, "explicit/model")
            finally:
                os.chdir(original_cwd)

    def test_load_without_dotenv_creates_nothing(self):
        with TemporaryDirectory() as tmp:
            original_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, {}, clear=True):
                    load_llm_config()
                self.assertFalse((Path(tmp) / ".env").exists())
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
