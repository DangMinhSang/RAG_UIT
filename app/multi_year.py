"""Year-aware and comparison query planning for UIT retrieval.

Detects standalone Vietnamese year mentions (1900..2099), comparison/change
cues, and builds per-year sub-queries so archived documents from a specific
year can be retrieved without cross-year confusion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import normalize

YEAR_MIN = 1900
YEAR_MAX = 2099
YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

# Vietnamese comparison / version-change cues. Phrases are matched as whole
# words (Unicode-aware lookarounds) after NFC + lowercase normalization.
COMPARISON_KEYWORDS = (
    "so sánh",
    "so với",
    "khác nhau",
    "khác gì",
    "gì khác",
    "khác biệt",
    "thay đổi",
    "giữa năm",
    "giữa các năm",
    "qua các năm",
    "các năm",
    "phiên bản cũ",
    "phiên bản mới",
    "phiên bản cũ/mới",
    "trước đây",
)

_Keyword = re.escape


def _canonical(text: str) -> str:
    return normalize("NFC", normalize("NFC", text).lower())


def _keyword_alternation(keywords: tuple[str, ...]) -> str:
    return "|".join(
        r"\s+".join(_Keyword(part) for part in keyword.split())
        for keyword in sorted(keywords, key=len, reverse=True)
    )


_COMPARISON_RE = re.compile(
    rf"(?<!\w)(?:{_keyword_alternation(COMPARISON_KEYWORDS)})(?!\w)"
)
_COMPARISON_PATTERNS = (
    re.compile(r"(?<!\w)từ\s+năm\b.{0,80}?(?<!\w)(?:đến|tới)\b"),
)

_STRICT_LEAD_WORDS = r"(?:và|hoặc|hay|với|đến|tới)"
_SOFT_LEAD_WORDS = r"(?:từ|giữa)"
_TRAIL_WORDS = r"(?:và|hoặc|hay|với|đến|tới|từ|giữa)"

_LEAD_CONNECTOR_RE = re.compile(
    rf"^(?:{_STRICT_LEAD_WORDS}\b[\s,;:.\-]*"
    rf"|{_SOFT_LEAD_WORDS}\b(?!\s*năm\b)[\s,;:.\-]*"
    rf"|[,;:.\-]\s*)+",
    re.IGNORECASE,
)
_TRAIL_CONNECTOR_RE = re.compile(
    rf"(?:[\s,;:.\-]+{_TRAIL_WORDS}\b|\s*[,;:.\-])+\s*$",
    re.IGNORECASE,
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?)])")
_SPACE_AFTER_OPEN_RE = re.compile(r"\(\s+")
_CONNECTOR_BEFORE_YEAR_RE = re.compile(
    r"(?<!\w)(?:và|hoặc|hay|với)\s+(?=(?<!\d)(?:19|20)\d{2}(?!\d))",
    re.IGNORECASE,
)
_CONNECTORS = r"(?:và|hoặc|hay|với|đến|tới|từ)"


@dataclass(frozen=True, slots=True)
class YearQuery:
    year: int
    query: str


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    query: str
    years: tuple[int, ...]
    is_comparison: bool
    statuses: tuple[str, ...]
    subqueries: tuple[YearQuery, ...]


def detect_years(query: str) -> tuple[int, ...]:
    """Return unique standalone years 1900..2099 in first-appearance order."""
    if not isinstance(query, str) or not query:
        return ()
    text = normalize("NFC", query)
    years: list[int] = []
    for match in YEAR_PATTERN.finditer(text):
        year = int(match.group())
        if YEAR_MIN <= year <= YEAR_MAX and year not in years:
            years.append(year)
    return tuple(years)


def is_comparison_question(query: str) -> bool:
    """True when the query compares or asks about changes across years."""
    if not isinstance(query, str) or not query:
        return False
    if len(detect_years(query)) >= 2:
        return True
    text = _canonical(query)
    if _COMPARISON_RE.search(text):
        return True
    return any(pattern.search(text) for pattern in _COMPARISON_PATTERNS)


def plan_retrieval(query: str) -> RetrievalPlan:
    """Build a retrieval plan for a Vietnamese user query."""
    if not isinstance(query, str):
        return RetrievalPlan(
            query="",
            years=(),
            is_comparison=False,
            statuses=("active",),
            subqueries=(),
        )
    years = detect_years(query)
    comparison = is_comparison_question(query)
    if not years and not comparison:
        return RetrievalPlan(
            query=query,
            years=(),
            is_comparison=False,
            statuses=("active",),
            subqueries=(),
        )
    subqueries = tuple(YearQuery(year, query_for_year(query, year)) for year in years)
    return RetrievalPlan(
        query=query,
        years=years,
        is_comparison=comparison,
        statuses=("active", "archived"),
        subqueries=subqueries,
    )


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN_RE.sub("(", text)
    text = _CONNECTOR_BEFORE_YEAR_RE.sub("", text)
    text = re.sub(r",\s*(?=(?<!\d)(?:19|20)\d{2}(?!\d))", " ", text)
    for _ in range(4):
        cleaned = _LEAD_CONNECTOR_RE.sub("", text)
        cleaned = _TRAIL_CONNECTOR_RE.sub("", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        if cleaned == text:
            break
        text = cleaned
    return text


def query_for_year(query: str, year: int) -> str:
    """Return a sub-query targeting ``year`` without other explicit years."""
    target = int(year)
    if not isinstance(query, str) or not query.strip():
        return f"năm {target}"
    text = normalize("NFC", query).strip()
    years = detect_years(text)
    others = [detected for detected in years if detected != target]
    if not others:
        text = re.sub(r"\s+", " ", text)
        if target in years:
            return text
        return f"{text} năm {target}"
    other_alternation = "|".join(str(detected) for detected in others)
    # Drop each other-year token together with an adjacent connector and the
    # optional "năm" prefix, so the remaining sentence stays readable.
    text = re.sub(
        rf"(?:(?<!\w){_CONNECTORS}\s+)?(?:năm\s+)?"
        rf"(?<!\d)(?:{other_alternation})(?!\d)"
        rf"(?:\s+{_CONNECTORS}(?!\w))?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = _tidy(text)
    if not text:
        return f"năm {target}"
    if target not in detect_years(text):
        return f"{text} năm {target}"
    return text
