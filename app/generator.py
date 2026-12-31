"""Grounded answer generation with validated citations for UIT questions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from json import JSONDecoder, dumps
import re
from typing import Any, Protocol
from urllib.parse import urlparse

from app.multi_year import plan_retrieval
from app.prompting import NO_DATA_TEXT, ContextSource, format_prompt_blocks
from app.retriever import RetrievalHit
from shared.config import load_llm_config
from shared.schema import (
    chunk_effective_year,
    classify_forum_author,
    classify_source_authority,
)

MAX_SOURCES = 5
PER_YEAR_SOURCES = 3
MAX_SOURCE_CHARS = 2000
EXCERPT_CHARS = 300
NO_ANSWER_TEXT = NO_DATA_TEXT
UNKNOWN_TITLE = "Không rõ tiêu đề"
UNKNOWN_SOURCE_NAME = "Không rõ"
UNKNOWN_SOURCE_TYPE = "unknown"

_SOURCE_TYPE_SUFFIXES = {"pdf", "docx", "doc", "html", "htm", "txt", "pptx", "xlsx"}
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)
_MARKER = re.compile(r"\[([0-9]+)\]")
_EXPECTED_JSON_KEYS = ("answer", "citations", "has_answer")
_UNTRUSTED_FORUM_DISPLAY_NAMES = {"thành viên", "khách", "guest", "system"}


class LLM(Protocol):
    """Callable that maps one prompt string to raw model output."""

    def __call__(self, prompt: str) -> str: ...


class GenerationUnavailableError(RuntimeError):
    """No LLM callable was supplied and no backend is configured in the environment."""


@dataclass(frozen=True, slots=True)
class Citation:
    index: int
    title: str
    source_type: str
    source_url: str | None
    published_date: str | None
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "published_date": self.published_date,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True, slots=True)
class GenerationResult:
    answer: str
    citations: tuple[Citation, ...]
    has_answer: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": [citation.to_dict() for citation in self.citations],
            "has_answer": self.has_answer,
        }

    def to_json(self) -> str:
        return dumps(self.to_dict(), ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class _Source:
    index: int
    title: str
    source_name: str
    source_type: str
    source_url: str | None
    published_date: str | None
    text: str
    authority_level: str
    effective_year: int | None
    display_author: str | None = None
    author_role: str | None = None


def _clean(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def _valid_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed.isoformat() if parsed.isoformat() == value else None


def _host(url: str | None) -> str | None:
    if not isinstance(url, str):
        return None
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() not in ("http", "https"):
            return None
        host = parsed.hostname
    except ValueError:
        return None
    return host.rstrip(".").lower() if host else None


def _is_forum_host(host: str | None) -> bool:
    return bool(host) and (host == "forum.uit.edu.vn" or host.endswith(".forum.uit.edu.vn"))


def _url_path(url: str | None) -> str:
    if not isinstance(url, str):
        return ""
    try:
        return urlparse(url.strip()).path.lower()
    except ValueError:
        return ""


def _source_type(metadata: Mapping[str, Any], source_url: str | None, host: str | None) -> str:
    if _is_forum_host(host):
        return "forum"
    declared = _clean(metadata.get("source_type"))
    if declared:
        return declared.lower()
    path = _url_path(source_url)
    leaf = path.rsplit("/", 1)[-1]
    suffix = leaf.rsplit(".", 1)[-1] if "." in leaf else ""
    if suffix in _SOURCE_TYPE_SUFFIXES:
        return "html" if suffix == "htm" else suffix
    return UNKNOWN_SOURCE_TYPE


def _forum_author_fields(metadata: Mapping[str, Any]) -> tuple[str, str, str]:
    raw_name = None
    for key in ("author_name", "author", "username"):
        raw_name = _clean(metadata.get(key))
        if raw_name is not None:
            break
    declared_display = _clean(metadata.get("display_author"))
    if raw_name is None and declared_display is not None:
        folded = declared_display.casefold()
        if folded.startswith("sinh viên ("):
            return declared_display, "sinh_vien", "community"
        if folded not in _UNTRUSTED_FORUM_DISPLAY_NAMES:
            raw_name = declared_display
    if raw_name is None:
        return declared_display or "Thành viên", "chua_ro", "community"
    author = classify_forum_author(raw_name)
    return author["display_author"], author["author_role"], author["authority_level"]


def _limit(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _collect_sources(hits: Sequence[RetrievalHit], max_chars: int) -> list[_Source]:
    sources: list[_Source] = []
    for hit in hits:
        chunk = hit.chunk
        text = chunk.text.strip() if isinstance(chunk.text, str) else ""
        if not text:
            continue
        metadata = chunk.metadata if isinstance(chunk.metadata, Mapping) else {}
        source_url = _clean(metadata.get("source_url"))
        host = _host(source_url)
        source_type = _source_type(metadata, source_url, host)
        published_date = _valid_date(chunk.published_date) or _valid_date(
            metadata.get("published_date")
        )
        display_author: str | None = None
        author_role: str | None = None
        forum_source = _is_forum_host(host) or (host is None and source_type == "forum")
        if forum_source:
            display_author, author_role, authority_level = _forum_author_fields(metadata)
        else:
            authority_level = classify_source_authority(
                source_type=source_type,
                source_url=source_url,
                source_name=_clean(metadata.get("source_name")),
                author_name=_clean(metadata.get("author_name")),
                declared=metadata.get("authority_level"),
            )
        sources.append(
            _Source(
                index=len(sources) + 1,
                title=_clean(metadata.get("title")) or UNKNOWN_TITLE,
                source_name=_clean(metadata.get("source_name")) or UNKNOWN_SOURCE_NAME,
                source_type=source_type,
                source_url=source_url,
                published_date=published_date,
                text=_limit(text, max_chars),
                authority_level=authority_level,
                effective_year=chunk_effective_year(chunk),
                display_author=display_author,
                author_role=author_role,
            )
        )
    return sources


def _plan_blocks(
    sources: Sequence[_Source], years: Sequence[int], max_hits: int
) -> list[tuple[int | None, list[_Source]]]:
    if years:
        per_year = min(PER_YEAR_SOURCES, max_hits)
        blocks: list[tuple[int | None, list[_Source]]] = []
        matched = False
        for year in years:
            matches = [source for source in sources if source.effective_year == year][:per_year]
            matched = matched or bool(matches)
            blocks.append((year, matches))
        if matched:
            return blocks
    return [(None, list(sources[:max_hits]))]


def _reindex_blocks(
    blocks: Sequence[tuple[int | None, Sequence[_Source]]]
) -> list[tuple[int | None, tuple[_Source, ...]]]:
    index = 0
    reindexed: list[tuple[int | None, tuple[_Source, ...]]] = []
    for year, sources in blocks:
        items = []
        for source in sources:
            index += 1
            items.append(replace(source, index=index))
        reindexed.append((year, tuple(items)))
    return reindexed


def _context_source(source: _Source) -> ContextSource:
    return ContextSource(
        index=source.index,
        title=source.title,
        source_name=source.source_name,
        source_type=source.source_type,
        authority_level=source.authority_level,
        effective_year=source.effective_year,
        published_date=source.published_date,
        text=source.text,
        display_author=source.display_author,
        author_role=source.author_role,
    )


def _render_prompt(
    question: str, sources: Sequence[_Source], max_hits: int
) -> tuple[str, tuple[_Source, ...]]:
    plan = plan_retrieval(question)
    blocks = _reindex_blocks(_plan_blocks(sources, plan.years, max_hits))
    prompt_sources = tuple(source for _, items in blocks for source in items)
    context_blocks = [
        (year, tuple(_context_source(source) for source in items))
        for year, items in blocks
    ]
    prompt = format_prompt_blocks(question, context_blocks)
    return prompt, prompt_sources


def build_prompt(
    question: str,
    hits: Sequence[RetrievalHit],
    *,
    max_hits: int = MAX_SOURCES,
    max_source_chars: int = MAX_SOURCE_CHARS,
) -> str:
    """Build the grounded prompt using the Part 6 context format."""
    if max_hits <= 0:
        raise ValueError("max_hits must be positive")
    if max_source_chars <= 0:
        raise ValueError("max_source_chars must be positive")
    question = question.strip() if isinstance(question, str) else ""
    sources = _collect_sources(hits, max_source_chars)
    prompt, _ = _render_prompt(question, sources, max_hits)
    return prompt


def _parse_json(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    candidates = [text]
    fenced = _FENCE.match(text)
    if fenced:
        candidates.insert(0, fenced.group(1))
    for candidate in candidates:
        decoder = JSONDecoder()
        position = 0
        while True:
            start = candidate.find("{", position)
            if start == -1:
                break
            try:
                value, end = decoder.raw_decode(candidate, start)
            except ValueError:
                position = start + 1
                continue
            if isinstance(value, dict) and any(key in value for key in _EXPECTED_JSON_KEYS):
                return value
            position = start + 1
    return None


def _coerce_index(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isascii() and stripped.isdigit():
            return int(stripped)
    return None


def _citation_items(raw: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    items = raw.get("citations")
    if not isinstance(items, list):
        return {}
    selected: dict[int, Mapping[str, Any]] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        index = _coerce_index(item.get("index"))
        if index is None or index in selected:
            continue
        selected[index] = item
    return selected


def _excerpt(source: _Source, model_excerpt: Any) -> str:
    text = " ".join(source.text.split())
    candidate = _clean(model_excerpt)
    if candidate and candidate in text:
        return _limit(candidate, EXCERPT_CHARS)
    return _limit(text, EXCERPT_CHARS)


def _citation(source: _Source, item: Mapping[str, Any] | None) -> Citation:
    return Citation(
        index=source.index,
        title=source.title,
        source_type=source.source_type,
        source_url=source.source_url,
        published_date=source.published_date,
        excerpt=_excerpt(source, item.get("excerpt") if item is not None else None),
    )


def _tidy_markers(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", line)
        line = re.sub(r"[ \t]+([,.;:!?])", r"\1", line)
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _grounded(
    answer: str,
    model_items: Mapping[int, Mapping[str, Any]],
    sources: Sequence[_Source],
) -> GenerationResult:
    by_index = {source.index: source for source in sources}
    marker_indices: list[int] = []

    def keep_marker(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if index in by_index:
            marker_indices.append(index)
            return match.group(0)
        return ""

    raw_markers = _MARKER.findall(answer)
    cleaned = _tidy_markers(_MARKER.sub(keep_marker, answer))
    if raw_markers and not marker_indices:
        return GenerationResult(NO_DATA_TEXT, (), False)
    if not cleaned:
        return GenerationResult(NO_DATA_TEXT, (), False)
    if marker_indices:
        selected = sorted(set(marker_indices))
    else:
        selected = sorted(index for index in model_items if index in by_index)
    if not selected:
        return GenerationResult(NO_DATA_TEXT, (), False)
    citations = tuple(
        _citation(by_index[index], model_items.get(index)) for index in selected
    )
    return GenerationResult(cleaned, citations, True)


def _normalize(
    raw: Mapping[str, Any] | None, sources: Sequence[_Source]
) -> GenerationResult:
    if raw is None:
        return GenerationResult(NO_DATA_TEXT, (), False)
    raw_answer = raw.get("answer")
    answer = raw_answer.strip() if isinstance(raw_answer, str) else ""
    model_items = _citation_items(raw)
    has_answer = raw.get("has_answer")
    if has_answer is False:
        cleaned = _tidy_markers(_MARKER.sub("", answer))
        return GenerationResult(cleaned or NO_DATA_TEXT, (), False)
    if not answer:
        return GenerationResult(NO_DATA_TEXT, (), False)
    if not isinstance(has_answer, bool):
        return GenerationResult(NO_DATA_TEXT, (), False)
    grounded = _grounded(answer, model_items, sources)
    if grounded.has_answer:
        return grounded
    return GenerationResult(NO_DATA_TEXT, (), False)


def default_llm() -> LLM:
    """Build an OpenAI-compatible chat client from the LLM_* environment variables."""
    config = load_llm_config()
    if config.base_url is None:
        raise GenerationUnavailableError(
            "No LLM configured: pass llm=... or set LLM_BASE_URL"
        )
    endpoint = config.endpoint
    assert endpoint is not None

    def call(prompt: str) -> str:
        import httpx

        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        payload = {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.temperature,
        }
        response = httpx.post(
            endpoint, json=payload, headers=headers, timeout=config.timeout
        )
        response.raise_for_status()
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM response has no message content") from exc
        if not isinstance(content, str):
            raise ValueError("LLM response content must be a string")
        return content

    return call


def generate(
    question: str,
    hits: Sequence[RetrievalHit],
    *,
    llm: LLM | None = None,
    max_hits: int = MAX_SOURCES,
    max_source_chars: int = MAX_SOURCE_CHARS,
) -> GenerationResult:
    """Generate a grounded answer and validated citations from retrieval hits.

    Without hits or a question, returns the no-answer result without calling the model.
    Malformed output, unknown citation indices, out-of-context markers, and ungrounded
    answers normalize to the no-answer result; citation metadata always comes from the
    source chunk, never from the model.
    """
    if max_hits <= 0:
        raise ValueError("max_hits must be positive")
    if max_source_chars <= 0:
        raise ValueError("max_source_chars must be positive")
    question = question.strip() if isinstance(question, str) else ""
    sources = _collect_sources(hits, max_source_chars)
    if not question or not sources:
        return GenerationResult(NO_DATA_TEXT, (), False)
    prompt, prompt_sources = _render_prompt(question, sources, max_hits)
    model = llm if llm is not None else default_llm()
    raw = model(prompt)
    if not isinstance(raw, str):
        return GenerationResult(NO_DATA_TEXT, (), False)
    return _normalize(_parse_json(raw), prompt_sources)
