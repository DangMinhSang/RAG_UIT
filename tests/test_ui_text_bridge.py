"""Bridge tests between interface copy and the local pipeline artifacts."""

import re
import unittest
from pathlib import Path

from app.prompting import NO_DATA_BY_LANGUAGE
from app.ui_text import LANGUAGE_LABELS, interface_text

UI_SOURCE = Path(__file__).resolve().parents[1] / "app" / "ui.py"
_COPY_REFERENCE = re.compile(r"copy\[([^\]]+)\]")
_QUOTED_KEY = re.compile(r'"([a-z][a-z0-9_]*)"')

REQUIRED_KEYS = {
    "title", "intro", "ask", "answer", "submit", "question", "placeholder",
    "blank", "working", "examples", "setup", "setup_hint", "sources",
    "sources_idle", "sources_empty", "source_note", "index_unavailable",
    "lookup_failed", "loopback_required", "check_llm_config",
    "key_requires_https", "embedding_path_required", "embedding_unavailable",
    "pdf", "forum", "forum_staff", "forum_student", "forum_member",
    "facebook", "web", "other_source", "demo", "local", "demo_scope",
    "local_scope", "published", "open_source", "no_source_link", "footer",
}

# LocalSetupError codes are looked up directly with copy.get(str(exc), ...).
LOCAL_SETUP_ERROR_CODES = (
    "loopback_required", "check_llm_config", "key_requires_https",
    "embedding_path_required", "embedding_unavailable",
)

PIPELINE_ARTIFACTS = ("data/vector_store/chroma", "uit_rag", "data/bm25_index.pkl")


def _copy_keys_referenced_by_ui() -> set[str]:
    source = UI_SOURCE.read_text(encoding="utf-8")
    referenced: set[str] = set()
    for expression in _COPY_REFERENCE.findall(source):
        referenced.update(_QUOTED_KEY.findall(expression))
    return referenced


class InterfaceTextPairTests(unittest.TestCase):
    def setUp(self):
        self.vi = interface_text("vi")
        self.en = interface_text("en")

    def test_vi_and_en_have_identical_non_empty_keys(self):
        self.assertEqual(set(self.vi), set(self.en))
        for language, copy in (("vi", self.vi), ("en", self.en)):
            with self.subTest(language=language):
                for key, value in copy.items():
                    self.assertIsInstance(value, str, key)
                    self.assertTrue(value.strip(), key)

    def test_language_labels_cover_both_languages(self):
        self.assertEqual(set(LANGUAGE_LABELS), {"vi", "en"})
        self.assertEqual(LANGUAGE_LABELS["vi"], "Tiếng Việt")
        self.assertEqual(LANGUAGE_LABELS["en"], "English")

    def test_required_keys_exist_in_both_languages(self):
        for language, copy in (("vi", self.vi), ("en", self.en)):
            with self.subTest(language=language):
                self.assertLessEqual(REQUIRED_KEYS, set(copy))
                self.assertLessEqual(set(LOCAL_SETUP_ERROR_CODES), set(copy))

    def test_every_copy_key_used_by_ui_exists(self):
        referenced = _copy_keys_referenced_by_ui()
        self.assertIn("answer", referenced)
        self.assertIn("sources_idle", referenced)
        self.assertIn("embedding_unavailable", LOCAL_SETUP_ERROR_CODES)
        for language, copy in (("vi", self.vi), ("en", self.en)):
            with self.subTest(language=language):
                self.assertLessEqual(referenced, set(copy))


class PipelineGuidanceCopyTests(unittest.TestCase):
    def setUp(self):
        self.vi = interface_text("vi")
        self.en = interface_text("en")

    def _assert_mentions(self, key: str, expected: tuple[str, ...]):
        for language, copy in (("vi", self.vi), ("en", self.en)):
            with self.subTest(key=key, language=language):
                for text in expected:
                    self.assertIn(text, copy[key])

    def test_setup_hint_lists_pipeline_artifacts_and_loopback_llm(self):
        self._assert_mentions("setup_hint", (
            *PIPELINE_ARTIFACTS,
            "RAG_UIT_EMBEDDING_MODEL",
            "EMBEDDING_MODEL",
            "BGE reranker",
            "LLM_BASE_URL",
            "127.0.0.1",
            "[::1]",
        ))

    def test_index_unavailable_points_at_pipeline_artifacts_and_reranker(self):
        self._assert_mentions("index_unavailable", (
            *PIPELINE_ARTIFACTS,
            "BGE reranker",
        ))

    def test_embedding_path_required_names_both_embedding_variables(self):
        self._assert_mentions(
            "embedding_path_required",
            ("RAG_UIT_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
        )

    def test_embedding_unavailable_describes_local_embedding_model(self):
        self._assert_mentions("embedding_unavailable", ("embedding",))

    def test_guidance_never_names_legacy_index_artifacts(self):
        for language, copy in (("vi", self.vi), ("en", self.en)):
            for key, value in copy.items():
                with self.subTest(language=language, key=key):
                    self.assertNotIn("data/chroma", value)
                    self.assertNotIn("uit_chunks", value)


class ExistingUiAssertionCopyTests(unittest.TestCase):
    def setUp(self):
        self.vi = interface_text("vi")
        self.en = interface_text("en")

    def test_english_strings_asserted_by_ui_tests(self):
        self.assertIn("Set LLM_BASE_URL", self.en["loopback_required"])
        self.assertIn("Staff role inferred, not verified", self.en["forum_staff"])
        self.assertEqual(self.en["answer"], "Answer")
        self.assertEqual(self.en["submit"], "Look up")
        self.assertEqual(self.en["pdf"], "PDF document")
        self.assertIn("Not enough information", NO_DATA_BY_LANGUAGE["en"])

    def test_vietnamese_strings_asserted_by_ui_tests(self):
        self.assertTrue(self.vi["blank"].startswith("Nhập câu hỏi"))
        self.assertIn("Nguồn sẽ hiện", self.vi["sources_idle"])
        self.assertEqual(self.vi["ask"], "Đặt câu hỏi")
        self.assertEqual(self.vi["answer"], "Câu trả lời")
        self.assertEqual(self.vi["submit"], "Tra cứu")
        self.assertEqual(self.vi["sources"], "Nguồn đối chiếu")
        self.assertEqual(self.vi["pdf"], "Văn bản PDF")


if __name__ == "__main__":
    unittest.main()
