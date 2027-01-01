"""Evaluation metrics for the UIT RAG pipeline (Part 6).

Provides Hit@K, MRR@K, and Abstention Rate over ``EvalCase`` records. No
third-party dependencies; the default no-answer phrase is taken from
``app.prompting.NO_DATA_TEXT`` when that module exists, with a local fallback.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_NO_DATA_TEXT",
    "EvalCase",
    "EvalSummary",
    "abstention_rate",
    "evaluate_abstention",
    "evaluate_cases",
    "evaluate_retrieval",
    "hit_at_k",
    "is_abstention",
    "mrr_at_k",
]

FALLBACK_NO_DATA_TEXT = (
    "Hiện tại mình chưa tìm thấy thông tin chính xác về vấn đề này "
    "trong nguồn dữ liệu UIT đã cập nhật."
)

ABSTENTION_MARKERS: tuple[str, ...] = (
    "chưa tìm thấy thông tin",
    "không tìm thấy thông tin",
    "chưa có thông tin",
    "không có thông tin",
    "không có dữ liệu",
    "không đủ thông tin",
    "không thể trả lời",
    "không thể xác định",
    "tôi không biết",
    "mình không biết",
    "i don't know",
    "i do not know",
    "not enough information",
    "insufficient information",
    "cannot answer",
    "unable to answer",
    "no information available",
    "does not contain information",
    "does not provide information",
)


def _resolve_no_data_text() -> str:
    """Return NO_DATA_TEXT from app.prompting if importable, else fallback."""
    try:
        from app.prompting import NO_DATA_TEXT  # type: ignore[import-not-found]
    except Exception:
        return FALLBACK_NO_DATA_TEXT
    if isinstance(NO_DATA_TEXT, str) and NO_DATA_TEXT.strip():
        return NO_DATA_TEXT
    return FALLBACK_NO_DATA_TEXT


DEFAULT_NO_DATA_TEXT = _resolve_no_data_text()


_APOSTROPHES = str.maketrans(dict.fromkeys("’‘‛ʼ＇", "'"))
_QUOTED_TEXT = re.compile(
    r'"[^"\n]*"|“[^”\n]*”|«[^»\n]*»'
    r"|(?<!\w)'(?:[^'\n]|(?<=\w)'(?=\w))*'(?!\w)"
)
_CLAUSE_BREAKS = re.compile(r"[.!?;,\r\n…]+")
_CLAUSE_MARKER = re.compile(
    r"(?:(?:hiện tại|hiện giờ|rất tiếc(?: là)?|xin lỗi|currently|unfortunately|sorry)(?: *: *| ))?"
    r"(?:(?:tôi|mình|chúng tôi|dữ liệu hiện có|nguồn dữ liệu|"
    r"i(?: am|'m)?|we|(?:the )?(?:provided |available )?(?:context|sources?)) )?"
    rf"(?:{'|'.join(map(re.escape, ABSTENTION_MARKERS))})\b"
)


def _normalize_text(text: str) -> str:
    """Normalize spelling for matching while preserving clause boundaries."""
    return unicodedata.normalize("NFC", text).casefold().translate(_APOSTROPHES)


def _phrase_key(normalized: str) -> str:
    without_punctuation = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in normalized
    )
    return " ".join(without_punctuation.split())


def _has_abstention_marker(normalized: str) -> bool:
    # Unwrap a standalone quoted answer; mask quotes embedded in a longer answer.
    text = normalized.strip().rstrip(".!?…").rstrip()
    if _QUOTED_TEXT.fullmatch(text):
        text = text[1:-1]
    unquoted = _QUOTED_TEXT.sub('"', text)
    return any(
        _CLAUSE_MARKER.match(" ".join(clause.lstrip(" \t([{*_").split()))
        for clause in _CLAUSE_BREAKS.split(unquoted)
    )


def _normalize_id(value: str) -> str:
    return value.strip() if isinstance(value, str) else str(value).strip()


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an int")
    if k <= 0:
        raise ValueError("k must be greater than 0")


def _dedupe_retrieved(retrieved_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for raw in retrieved_ids:
        item = _normalize_id(raw)
        if not item or item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def _relevant_set(relevant_ids: Sequence[str]) -> set[str]:
    return {item for raw in relevant_ids if (item := _normalize_id(raw))}


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """1.0 if any relevant ID is in the top-k retrieved IDs, else 0.0."""
    _validate_k(k)
    relevant = _relevant_set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = _dedupe_retrieved(retrieved_ids)[:k]
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Reciprocal rank of the first relevant ID within top-k; 0.0 if none."""
    _validate_k(k)
    relevant = _relevant_set(relevant_ids)
    if not relevant:
        return 0.0
    for rank, item in enumerate(_dedupe_retrieved(retrieved_ids)[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def is_abstention(
    predicted_answer: str | None,
    answered: bool | None = None,
    *,
    no_answer_text: str | None = None,
) -> bool:
    """Decide whether a prediction is an abstention ("no answer").

    An explicit ``answered`` flag wins: ``False`` abstains, ``True`` does not.
    When ``answered`` is ``None``, ``None``/blank text counts as abstention, as
    does text matching the configured no-answer phrase or a clause starting
    with a known abstention marker, optionally after introductory words.
    """
    if answered is False:
        return True
    if answered is True:
        return False
    if predicted_answer is None:
        return True
    if not isinstance(predicted_answer, str):
        predicted_answer = str(predicted_answer)
    normalized = _normalize_text(predicted_answer)
    key = _phrase_key(normalized)
    if not key:
        return True
    if any(
        key == _phrase_key(_normalize_text(phrase))
        for phrase in (no_answer_text, DEFAULT_NO_DATA_TEXT)
        if phrase
    ):
        return True
    return _has_abstention_marker(normalized)


def abstention_rate(
    predicted_answers: Sequence[str | None],
    expected_answerable: Sequence[bool] | None = None,
    *,
    no_answer_text: str | None = None,
) -> float:
    """Fraction of predictions judged as abstentions (0.0 for empty input).

    ``expected_answerable`` is accepted for API symmetry with gold data; when
    given it must match ``predicted_answers`` in length.
    """
    predictions = list(predicted_answers)
    if expected_answerable is not None and len(expected_answerable) != len(predictions):
        raise ValueError("expected_answerable must have same length as predicted_answers")
    if not predictions:
        return 0.0
    abstained = sum(
        1 for prediction in predictions
        if is_abstention(prediction, no_answer_text=no_answer_text)
    )
    return abstained / len(predictions)


@dataclass(frozen=True, slots=True)
class EvalCase:
    question: str
    relevant_ids: tuple[str, ...]          # expected source/chunk ids
    retrieved_ids: tuple[str, ...] = ()    # ranked retrieval IDs (best first)
    answered: bool | None = None           # explicit flag; None infers from text
    expected_answerable: bool = True       # gold: should system answer?
    predicted_answer: str | None = None    # optional generated answer


@dataclass(frozen=True, slots=True)
class EvalSummary:
    hit_at_k: float
    mrr_at_k: float
    abstention_rate: float
    total: int
    answerable: int
    unanswerable: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "hit_at_k": self.hit_at_k,
            "mrr_at_k": self.mrr_at_k,
            "abstention_rate": self.abstention_rate,
            "total": self.total,
            "answerable": self.answerable,
            "unanswerable": self.unanswerable,
        }


def _case_abstains(case: EvalCase, *, no_answer_text: str | None = None) -> bool:
    return is_abstention(case.predicted_answer, case.answered, no_answer_text=no_answer_text)


def evaluate_retrieval(cases: Sequence[EvalCase], *, k: int = 5) -> EvalSummary:
    """Average Hit@K and MRR@K over cases that have relevant IDs."""
    _validate_k(k)
    items = list(cases)
    scored = [case for case in items if _relevant_set(case.relevant_ids)]
    total = len(items)
    answerable = sum(1 for case in items if case.expected_answerable)
    if scored:
        hit = sum(hit_at_k(c.retrieved_ids, c.relevant_ids, k) for c in scored) / len(scored)
        mrr = sum(mrr_at_k(c.retrieved_ids, c.relevant_ids, k) for c in scored) / len(scored)
    else:
        hit = 0.0
        mrr = 0.0
    return EvalSummary(
        hit_at_k=hit,
        mrr_at_k=mrr,
        abstention_rate=0.0,
        total=total,
        answerable=answerable,
        unanswerable=total - answerable,
    )


def evaluate_cases(
    cases: Sequence[EvalCase],
    *,
    k: int = 5,
    no_answer_text: str | None = None,
) -> EvalSummary:
    """Aggregate retrieval and abstention metrics over all cases."""
    _validate_k(k)
    items = list(cases)
    retrieval = evaluate_retrieval(items, k=k)
    if not items:
        return retrieval
    abstained = sum(1 for case in items if _case_abstains(case, no_answer_text=no_answer_text))
    return EvalSummary(
        hit_at_k=retrieval.hit_at_k,
        mrr_at_k=retrieval.mrr_at_k,
        abstention_rate=abstained / len(items),
        total=retrieval.total,
        answerable=retrieval.answerable,
        unanswerable=retrieval.unanswerable,
    )


def evaluate_abstention(
    cases: Sequence[EvalCase],
    *,
    no_answer_text: str | None = None,
) -> float:
    """Overall fraction of cases in which the system abstained."""
    items = list(cases)
    if not items:
        return 0.0
    abstained = sum(1 for case in items if _case_abstains(case, no_answer_text=no_answer_text))
    return abstained / len(items)
