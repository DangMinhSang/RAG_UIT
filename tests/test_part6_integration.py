"""Offline checks across chunk loading, retrieval, citation validation and eval."""

import json
import sys
import unittest
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.eval import EvalCase, evaluate_cases
from app.generator import generate
from app.prompting import NO_DATA_TEXT, SYSTEM_PROMPT
from app.retriever import Retriever
from data_pipeline.chunking import load_chunks
from shared.schema import Chunk


MOCK_DATA = Path(__file__).resolve().parents[1] / "data" / "mock_chunks.jsonl"


class SnapshotSearch:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query: str, limit: int) -> list[Chunk]:
        return self.chunks[:limit]


class FlatReranker:
    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [1.0] * len(pairs)


class Part6IntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        chunks = load_chunks(MOCK_DATA)
        # Missing year metadata must not turn this source into evidence for any year.
        chunks = [Chunk("undated", "Nội dung chung, không ghi năm áp dụng."), *chunks]
        self.retriever = Retriever(
            SnapshotSearch(chunks), SnapshotSearch([]), FlatReranker(),
            today=lambda: date(2026, 12, 31),
        )

    def test_comparison_cites_active_and_archived_sources_from_separate_contexts(self):
        question = "So sánh số tín chỉ tối đa năm 2013 và 2026"
        entries = self.retriever.retrieve_by_year(question)
        hits = [hit for entry in entries for hit in entry.hits]

        def model(prompt: str) -> str:
            context = prompt.removeprefix(SYSTEM_PROMPT)
            self.assertIn("<context>\nNăm: 2013\n[1]", context)
            self.assertIn("</context>\n\n<context>\nNăm: 2026\n[2]", context)
            self.assertNotIn("Nội dung chung, không ghi năm áp dụng.", context)
            return json.dumps({
                "answer": "| Tiêu chí | Năm 2013 | Năm 2026 |\n"
                          "| --- | --- | --- |\n| Tín chỉ tối đa | 20 [1] | 24 [2] |",
                "citations": [{"index": 1}, {"index": 2}],
                "has_answer": True,
            })

        result = generate(question, hits, llm=model)
        self.assertTrue(result.has_answer)
        self.assertEqual([citation.published_date for citation in result.citations],
                         ["2013-09-01", "2026-09-01"])
        summary = evaluate_cases([EvalCase(
            question=question,
            relevant_ids=("mock_pdf_2013", "mock_pdf_2026"),
            retrieved_ids=tuple(hit.chunk.chunk_id for hit in hits),
            answered=result.has_answer,
            predicted_answer=result.answer,
        )])
        self.assertEqual((summary.hit_at_k, summary.mrr_at_k, summary.abstention_rate),
                         (1.0, 1.0, 0.0))

    def test_chat_request_uses_qwen_default_with_system_and_user_roles(self):
        question = "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?"
        hits = self.retriever.retrieve(question)
        model_response = {
            "answer": "Tối đa 24 tín chỉ [1].", "citations": [{"index": 1}], "has_answer": True,
        }

        @contextmanager
        def stream(method, url, *, json, headers, timeout):
            self.assertEqual(method, "POST")
            self.assertEqual(url, "http://127.0.0.1:8000/v1/chat/completions")
            self.assertEqual(json["model"], "Qwen/Qwen2.5-7B-Instruct")
            self.assertEqual(json["temperature"], 0.0)
            policy, user = json["messages"]
            self.assertEqual(policy, {"role": "system", "content": SYSTEM_PROMPT})
            self.assertEqual(user["role"], "user")
            self.assertTrue(user["content"].startswith("<context>\nNăm: 2026\n"))
            self.assertTrue(user["content"].endswith(f"Câu hỏi của sinh viên: {question}"))
            yield response

        raw = json.dumps({"choices": [{"message": {"content": json.dumps(model_response)}}]}).encode()
        response = SimpleNamespace(
            headers={},
            raise_for_status=lambda: None,
            iter_raw=lambda: iter((raw,)),
        )
        with (
            patch.dict("os.environ", {"LLM_BASE_URL": "http://127.0.0.1:8000/v1"}, clear=True),
            patch.dict(sys.modules, {"httpx": SimpleNamespace(stream=stream)}),
        ):
            result = generate(question, hits)
        self.assertTrue(result.has_answer)
        self.assertEqual(result.citations[0].published_date, "2026-09-01")

    def test_missing_year_abstains_before_calling_the_model(self):
        question = "Học phí năm 2024 là bao nhiêu?"
        hits = self.retriever.retrieve(question)

        def model(prompt: str) -> str:
            self.fail("Undated evidence must not be sent to the model for an explicit year")

        result = generate(question, hits, llm=model)
        self.assertEqual(hits, [])
        self.assertEqual((result.answer, result.citations, result.has_answer),
                         (NO_DATA_TEXT, (), False))


if __name__ == "__main__":
    unittest.main()
