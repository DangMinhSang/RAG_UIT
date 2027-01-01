"""Data and presentation boundaries for the Streamlit research desk."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from app.generator import LLM, PER_YEAR_SOURCES, GenerationResult, default_llm, generate
from app.multi_year import plan_retrieval
from app.prompting import AnswerLanguage
from app.retriever import RetrievalHit, Retriever
from data_pipeline.chunking import load_chunks
from shared.config import DEFAULT_MOCK_CHUNKS_PATH, LLMConfig, load_llm_config

@dataclass(frozen=True)
class DemoExample:
    label: str
    question: str
    answer: str = ""


DEMO_EXAMPLES: dict[AnswerLanguage, tuple[DemoExample, ...]] = {
    "vi": (
        DemoExample(
            "So sánh 2013 và 2026",
            "Số tín chỉ tối đa năm 2013 và 2026 khác nhau thế nào?",
            "| Tiêu chí | Năm 2013 | Năm 2026 |\n| --- | --- | --- |\n"
            "| Tín chỉ tối đa mỗi học kỳ | 20 [1] | 24 [2] |",
        ),
        DemoExample(
            "Giới hạn tín chỉ năm 2026",
            "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?",
            "Theo quy chế mẫu năm 2026, sinh viên được đăng ký tối đa 24 tín chỉ mỗi học kỳ [1].",
        ),
        DemoExample("Năm chưa có tài liệu", "Học phí năm 2024 là bao nhiêu?"),
    ),
    "en": (
        DemoExample(
            "Compare 2013 and 2026",
            "How did the credit limit change between 2013 and 2026?",
            "| Criterion | 2013 | 2026 |\n| --- | --- | --- |\n"
            "| Maximum credits per semester | 20 [1] | 24 [2] |",
        ),
        DemoExample(
            "2026 credit limit",
            "How many credits can students register for in 2026?",
            "In the 2026 sample policy, students can register for up to 24 credits per semester [1].",
        ),
        DemoExample("Try a year with no records", "What was the tuition fee in 2024?"),
    ),
}
_DEMO_CHUNK_IDS = (("mock_pdf_2013", "mock_pdf_2026"), ("mock_pdf_2026",), ())
_LOOPBACK_URL = re.compile(r"https?://(?:127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?(?:/[a-zA-Z0-9._/-]*)?")
_CITATION_MARKER = re.compile(r"\[[0-9]{1,3}\]")
_TABLE_DIVIDER = re.compile(r":?-{3,}:?")
MAX_UI_YEARS = 6


class LocalSetupError(ValueError):
    """The UI cannot safely use the configured local backend."""


class DemoQuestionUnavailable(ValueError):
    """The demo only has prepared answers for its suggested questions."""


class TooManyYears(ValueError):
    """The comparison contains too many distinct years for one request."""


def _question_key(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip("?!. ")


def answer_demo(question: str, *, language: AnswerLanguage = "vi") -> GenerationResult:
    key = _question_key(question)
    for index, ids in enumerate(_DEMO_CHUNK_IDS):
        if any(key == _question_key(examples[index].question) for examples in DEMO_EXAMPLES.values()):
            if not ids:
                return generate(question, [], language=language)
            chunks = {chunk.chunk_id: chunk for chunk in load_chunks(DEFAULT_MOCK_CHUNKS_PATH)}
            hits = [RetrievalHit(chunks[chunk_id], 1.0, 0.0, 1.0) for chunk_id in ids]
            answer = DEMO_EXAMPLES[language][index].answer
            response = json.dumps({"has_answer": True, "answer": answer}, ensure_ascii=False)
            return generate(question, hits, llm=lambda _: response, language=language)
    raise DemoQuestionUnavailable


def answer_question(
    question: str, retriever: Retriever, llm: LLM, *, language: AnswerLanguage = "vi",
) -> GenerationResult:
    plan = plan_retrieval(question)
    if len(plan.years) > MAX_UI_YEARS:
        raise TooManyYears
    if len(plan.years) > 1:
        groups = retriever.retrieve_by_year(question)
        hits = [hit for group in groups for hit in group.hits]
        return generate(question, hits, llm=llm, max_hits=max(1, PER_YEAR_SOURCES * len(groups)), language=language)
    return generate(question, retriever.retrieve(question), llm=llm, language=language)


def load_local_chat_config() -> LLMConfig:
    raw_url = os.getenv("LLM_BASE_URL", "").strip()
    if not _LOOPBACK_URL.fullmatch(raw_url):
        raise LocalSetupError("loopback_required")
    try:
        _ = urlsplit(raw_url).port
        config = load_llm_config()
    except ValueError:
        raise LocalSetupError("check_llm_config") from None
    if raw_url.startswith("http:") and config.api_key is not None:
        raise LocalSetupError("key_requires_https")
    return config


def local_chat_client() -> LLM:
    # Do not route this loopback-only connection through environment proxy settings.
    return default_llm(config=load_local_chat_config(), trust_env=False)


def open_local_index() -> Retriever:
    """Open the persistent pipeline index (Chroma + BM25) in local mode."""
    from app import pipeline_index
    from shared.schema import IndexNotReadyError

    model_path = os.getenv("RAG_UIT_EMBEDDING_MODEL", "").strip()
    if model_path:
        if not Path(model_path).is_dir():
            raise LocalSetupError("embedding_path_required")
        model_name = str(Path(model_path).resolve())
    else:
        model_name = pipeline_index.resolve_embedding_model()
    try:
        embed_query = pipeline_index.build_embed_query(model_name)
    except IndexNotReadyError:
        raise LocalSetupError("embedding_unavailable") from None
    return pipeline_index.open_pipeline_index(embed_query=embed_query)


def _inline(text: str) -> str:
    safe = escape(text)
    safe = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", safe)
    return _CITATION_MARKER.sub(lambda match: f'<span class="ref-number">{match[0]}</span>', safe)


def _cells(line: str) -> list[str]:
    if not line.startswith("|") or not line.endswith("|"):
        return []
    return [cell.strip() for cell in line[1:-1].split("|")]


def render_answer(answer: str, *, language: AnswerLanguage = "vi") -> str:
    """Render escaped text and simple Markdown tables, never model HTML or links."""
    lines = [line.strip() for line in answer.splitlines()]
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        cells = _cells(line)
        divider = _cells(lines[index + 1]) if index + 1 < len(lines) else []
        if len(cells) >= 2 and len(cells) == len(divider) and all(map(_TABLE_DIVIDER.fullmatch, divider)):
            heads = "".join(f'<th scope="col">{_inline(cell)}</th>' for cell in cells)
            rows: list[str] = []
            index += 2
            while index < len(lines) and len(row := _cells(lines[index])) == len(cells):
                rows.append("<tr>" + "".join(f"<td>{_inline(cell)}</td>" for cell in row) + "</tr>")
                index += 1
            label = "Bảng so sánh" if language == "vi" else "Comparison table"
            blocks.append(f'<div class="comparison-table" tabindex="0" role="region" aria-label="{label}">'
                          f'<table><thead><tr>{heads}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
            continue
        if line:
            blocks.append(f"<p>{_inline(line)}</p>")
        index += 1
    return '<div class="research-answer">' + "".join(blocks) + "</div>"
