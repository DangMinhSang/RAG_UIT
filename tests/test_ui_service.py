import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.generator import GenerationResult
from app.prompting import NO_DATA_TEXT, SYSTEM_PROMPT, split_prompt_messages
from app.retriever import RetrievalHit
from data_pipeline.chunking import load_chunks
from shared.config import DEFAULT_MOCK_CHUNKS_PATH
from shared.schema import IndexNotReadyError
from app.ui_service import (
    DEMO_EXAMPLES,
    DemoQuestionUnavailable,
    LocalSetupError,
    answer_demo,
    answer_question,
    load_local_chat_config,
    open_local_index,
    render_answer,
)


class DemoTests(unittest.TestCase):
    def test_comparison_has_two_fixture_citations(self):
        result = answer_demo(DEMO_EXAMPLES["vi"][0].question)
        self.assertTrue(result.has_answer)
        self.assertIn("20 [1]", result.answer)
        self.assertIn("24 [2]", result.answer)
        self.assertEqual([c.published_date for c in result.citations], ["2013-09-01", "2026-09-01"])

    def test_missing_year_returns_no_data(self):
        self.assertEqual(answer_demo(DEMO_EXAMPLES["vi"][2].question), GenerationResult(NO_DATA_TEXT, (), False))

    def test_unrelated_question_does_not_get_a_scripted_answer(self):
        with self.assertRaises(DemoQuestionUnavailable):
            answer_demo("Khi nào có kết quả xét học bổng?")


class LocalTests(unittest.TestCase):
    def test_comparison_uses_grouped_retrieval(self):
        retriever = Mock()
        retriever.retrieve_by_year.return_value = ()
        model = Mock(side_effect=AssertionError("No evidence; model must not be called"))
        self.assertFalse(answer_question(DEMO_EXAMPLES["vi"][0].question, retriever, model).has_answer)
        retriever.retrieve_by_year.assert_called_once_with(DEMO_EXAMPLES["vi"][0].question)
        retriever.retrieve.assert_not_called()
        model.assert_not_called()

    def test_academic_range_retains_evidence_from_each_year(self):
        question = "Quy chế đăng ký tín chỉ năm học 2025–2026?"
        retriever = Mock()
        retriever.retrieve_by_year.return_value = ()
        retriever.retrieve.return_value = ()
        self.assertFalse(answer_question(question, retriever, Mock()).has_answer)
        retriever.retrieve_by_year.assert_called_once_with(question)
        retriever.retrieve.assert_not_called()

    def test_ordinary_question_uses_flat_retrieval(self):
        retriever = Mock()
        retriever.retrieve.return_value = ()
        model = Mock()
        question = "Đăng ký học phần thế nào?"
        self.assertFalse(answer_question(question, retriever, model).has_answer)
        retriever.retrieve.assert_called_once_with(question)
        retriever.retrieve_by_year.assert_not_called()

    def test_live_answer_uses_english_system_policy_with_original_evidence(self):
        chunk = next(chunk for chunk in load_chunks(DEFAULT_MOCK_CHUNKS_PATH)
                     if chunk.chunk_id == "mock_pdf_2026")
        retriever = Mock()
        retriever.retrieve.return_value = [RetrievalHit(chunk, 1.0, 0.0, 1.0)]
        model = Mock(return_value='{"answer": "Up to 24 credits [1].", "has_answer": true}')
        question = "What is the maximum number of credits?"

        result = answer_question(question, retriever, model, language="en")

        messages = split_prompt_messages(model.call_args.args[0])
        self.assertEqual([msg["role"] for msg in messages], ["system", "user"])
        self.assertIn("Write the answer in English", messages[0]["content"])
        self.assertNotIn("Dùng tiếng Việt", messages[0]["content"])
        self.assertIn(chunk.text, messages[1]["content"])
        self.assertEqual(result.answer, "Up to 24 credits [1].")
        self.assertIn(result.citations[0].excerpt, chunk.text)

        answer_question(question, retriever, model)
        self.assertEqual(split_prompt_messages(model.call_args.args[0])[0]["content"], SYSTEM_PROMPT)

    def test_plain_http_accepts_loopback_without_credentials(self):
        with patch.dict(os.environ, {"LLM_BASE_URL": "http://127.0.0.1:8000/v1"}, clear=True):
            self.assertEqual(load_local_chat_config().endpoint, "http://127.0.0.1:8000/v1/chat/completions")

    def test_rejects_non_loopback_ambiguous_urls_and_cleartext_keys(self):
        for url, key in (
            ("https://example.test/v1", ""),
            ("http://127.0.0.1.evil.test/v1", ""),
            ("http://name:secret@127.0.0.1:8000/v1", ""),
            ("http://127.0.0.1:8000/v1?key=secret", ""),
            ("http://127.0.0.1:8000/v1#secret", ""),
            ("http://127.0.0.1:8000/v1", "secret"),
        ):
            with self.subTest(url=url, key=bool(key)), patch.dict(
                os.environ, {"LLM_BASE_URL": url, "LLM_API_KEY": key}, clear=True,
            ):
                with self.assertRaises(LocalSetupError) as failure:
                    load_local_chat_config()
                self.assertNotIn("secret", str(failure.exception))


class OpenLocalIndexTests(unittest.TestCase):
    def test_explicit_model_dir_is_resolved_and_passed_to_embed_query_builder(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            model_dir = str(Path(raw_dir).resolve())
            embed_query = Mock(name="embed_query")
            retriever = Mock(name="retriever")
            with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": f" {raw_dir} "}, clear=False), \
                    patch("app.pipeline_index.build_embed_query", return_value=embed_query) as build, \
                    patch("app.pipeline_index.open_pipeline_index", return_value=retriever) as open_index:
                result = open_local_index()
        self.assertIs(result, retriever)
        build.assert_called_once_with(model_dir)
        open_index.assert_called_once_with(embed_query=embed_query)

    def test_missing_model_dir_raises_embedding_path_required_before_build(self):
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "does/not/exist"}, clear=False), \
                patch("app.pipeline_index.build_embed_query") as build, \
                patch("app.pipeline_index.open_pipeline_index") as open_index:
            with self.assertRaises(LocalSetupError) as failure:
                open_local_index()
        self.assertEqual(str(failure.exception), "embedding_path_required")
        build.assert_not_called()
        open_index.assert_not_called()

    def test_embedding_load_failure_maps_to_embedding_unavailable(self):
        with tempfile.TemporaryDirectory() as raw_dir, \
                patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": raw_dir}, clear=False), \
                patch("app.pipeline_index.build_embed_query", side_effect=IndexNotReadyError("boom")), \
                patch("app.pipeline_index.open_pipeline_index") as open_index:
            with self.assertRaises(LocalSetupError) as failure:
                open_local_index()
        self.assertEqual(str(failure.exception), "embedding_unavailable")
        self.assertIsNone(failure.exception.__cause__)
        open_index.assert_not_called()

    def test_index_not_ready_propagates(self):
        with tempfile.TemporaryDirectory() as raw_dir, \
                patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": raw_dir}, clear=False), \
                patch("app.pipeline_index.build_embed_query", return_value=Mock()), \
                patch("app.pipeline_index.open_pipeline_index", side_effect=IndexNotReadyError("no index")):
            with self.assertRaises(IndexNotReadyError):
                open_local_index()

    def test_unset_env_uses_pipeline_embedding_model_resolution(self):
        embed_query = Mock(name="embed_query")
        retriever = Mock(name="retriever")
        with patch.dict(os.environ, {}, clear=True), \
                patch("app.pipeline_index.resolve_embedding_model", return_value="BAAI/bge-m3") as resolve, \
                patch("app.pipeline_index.build_embed_query", return_value=embed_query) as build, \
                patch("app.pipeline_index.open_pipeline_index", return_value=retriever) as open_index:
            result = open_local_index()
        self.assertIs(result, retriever)
        resolve.assert_called_once_with()
        build.assert_called_once_with("BAAI/bge-m3")
        open_index.assert_called_once_with(embed_query=embed_query)

    def test_blank_env_uses_pipeline_embedding_model_resolution(self):
        embed_query = Mock(name="embed_query")
        with patch.dict(os.environ, {"RAG_UIT_EMBEDDING_MODEL": "   "}, clear=True), \
                patch("app.pipeline_index.resolve_embedding_model", return_value="BAAI/bge-m3") as resolve, \
                patch("app.pipeline_index.build_embed_query", return_value=embed_query) as build, \
                patch("app.pipeline_index.open_pipeline_index", return_value=Mock()):
            open_local_index()
        resolve.assert_called_once_with()
        build.assert_called_once_with("BAAI/bge-m3")


class RenderingTests(unittest.TestCase):
    def test_model_text_does_not_create_html_or_external_media(self):
        html = render_answer("<img src=x> ![preview](https://example.test/pixel) [2]")
        self.assertIn("&lt;img", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("href=", html)
        self.assertIn('<span class="ref-number">[2]</span>', html)

    def test_markdown_year_comparison_becomes_accessible_table(self):
        html = render_answer("| Tiêu chí | Năm 2026 |\n| --- | --- |\n| Tín chỉ | 24 [1] |")
        self.assertIn('<th scope="col">Năm 2026</th>', html)
        self.assertIn("<td>Tín chỉ</td>", html)
