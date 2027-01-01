"""Grounded answer generation with validated citations for UIT questions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from itertools import islice
from json import dumps, loads
import re
from typing import Any, Protocol
from urllib.parse import urlparse

from app.multi_year import plan_retrieval
from app.prompting import (
    NO_DATA_BY_LANGUAGE,
    NO_DATA_TEXT,
    AnswerLanguage,
    ContextSource,
    format_prompt_blocks,
    split_prompt_messages,
)
from app.retriever import RetrievalHit
from shared.config import LLMConfig, load_llm_config
from shared.schema import (
    chunk_effective_year,
    classify_forum_author,
    classify_source_authority,
    mask_forum_student_id,
    source_url_host,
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
_FACEBOOK_HOSTS = ("facebook.com", "fb.com")
_FACEBOOK_SOURCE_TYPES = {"facebook", "facebook_post"}
_MARKER = re.compile(r"\[([0-9]+)\]")
_JSON_FENCE = re.compile(r"```(?:json)?[^\S\r\n]*\r?\n(.*)\r?\n```", re.IGNORECASE | re.DOTALL)
_MAX_MODEL_OUTPUT_CHARS = 65536
_MAX_HTTP_RESPONSE_BYTES = 1024 * 1024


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
    author_role: str | None = None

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
    text_truncated: bool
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


def _matches_host(host: str | None, domain: str) -> bool:
    return host is not None and (host == domain or host.endswith("." + domain))


def _source_type(metadata: Mapping[str, Any], raw_url: Any, host: str | None) -> str:
    declared = (_clean(metadata.get("source_type")) or "").lower()
    if _matches_host(host, "forum.uit.edu.vn") or (host is None and declared == "forum"):
        return "forum"
    if any(_matches_host(host, domain) for domain in _FACEBOOK_HOSTS):
        return declared if declared in _FACEBOOK_SOURCE_TYPES else "facebook"
    if declared and declared != "forum":
        return declared
    path = urlparse(raw_url).path.lower() if host is not None else ""
    leaf = path.rsplit("/", 1)[-1]
    suffix = leaf.rsplit(".", 1)[-1] if "." in leaf else ""
    if suffix in _SOURCE_TYPE_SUFFIXES:
        return "html" if suffix == "htm" else suffix
    return UNKNOWN_SOURCE_TYPE


def _forum_author_fields(metadata: Mapping[str, Any]) -> tuple[str, str, str]:
    for key in ("author_name", "author", "username"):
        raw_name = _clean(metadata.get(key))
        if raw_name is not None:
            author = classify_forum_author(raw_name)
            return author["display_author"], author["author_role"], author["authority_level"]
    display = _clean(metadata.get("display_author")) or "Thành viên"
    folded = display.casefold()
    if re.fullmatch(r"sinh viên \([0-9]{4}\*{4}\)", folded):
        return display, "sinh_vien", "community"
    masked = mask_forum_student_id(display)
    if masked is not None:
        ascii_id = re.fullmatch(r"[0-9]{7,10}|sinh viên \([0-9]{7,10}\)", folded)
        return masked, "sinh_vien" if ascii_id else "chua_ro", "community"
    return display, "chua_ro", "community"


def _limit(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _collect_sources(hits: Sequence[RetrievalHit], max_chars: int) -> list[_Source]:
    sources: list[_Source] = []
    seen: set[str] = set()
    for hit in hits:
        chunk = hit.chunk
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        text = chunk.text.strip() if isinstance(chunk.text, str) else ""
        if not text:
            continue
        metadata = chunk.metadata if isinstance(chunk.metadata, Mapping) else {}
        raw_url = metadata.get("source_url")
        host = source_url_host(raw_url)
        source_type = _source_type(metadata, raw_url, host)
        published_date = _valid_date(chunk.published_date) or _valid_date(
            metadata.get("published_date")
        )
        display_author: str | None = None
        author_role: str | None = None
        if source_type == "forum":
            display_author, author_role, authority_level = _forum_author_fields(metadata)
            if host is None:
                authority_level = "community"
                if author_role == "giang_vien_can_bo":
                    author_role = "chua_ro"
        else:
            authority_level = classify_source_authority(
                source_type=source_type,
                source_url=raw_url,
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
                source_url=raw_url if host is not None else None,
                published_date=published_date,
                text=_limit(text, max_chars),
                authority_level=authority_level,
                effective_year=chunk_effective_year(chunk),
                text_truncated=len(text) > max_chars,
                display_author=display_author,
                author_role=author_role,
            )
        )
    return sources


def _plan_blocks(
    sources: Sequence[_Source], years: Sequence[int], max_hits: int
) -> list[tuple[int | None, list[_Source]]]:
    if not years:
        return [(None, list(sources[:max_hits]))]

    per_year = min(PER_YEAR_SOURCES, max_hits)
    matches: dict[int, list[_Source]] = {year: [] for year in years}
    for source in sources:
        year = source.effective_year
        if year is not None and year in matches and len(matches[year]) < per_year:
            matches[year].append(source)

    # Allocate one hit per year each round, then render in question order.
    ranked = (
        (year, items[rank])
        for rank in range(per_year)
        for year, items in matches.items()
        if rank < len(items)
    )
    selected: dict[int, list[_Source]] = {}
    for year, source in islice(ranked, min(max_hits, per_year * len(matches))):
        selected.setdefault(year, []).append(source)
    return [(year, selected[year]) for year in years if year in selected]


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
    question: str, sources: Sequence[_Source], max_hits: int, *, language: AnswerLanguage = "vi",
) -> tuple[str, tuple[_Source, ...]]:
    plan = plan_retrieval(question)
    blocks = _reindex_blocks(_plan_blocks(sources, plan.years, max_hits))
    prompt_sources = tuple(source for _, items in blocks for source in items)
    context_blocks = [
        (year, tuple(_context_source(source) for source in items))
        for year, items in blocks
    ]
    prompt = format_prompt_blocks(question, context_blocks, language=language)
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


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_json(raw: str) -> dict[str, Any] | None:
    if len(raw) > _MAX_MODEL_OUTPUT_CHARS:
        return None
    text = raw.strip()
    fence = _JSON_FENCE.fullmatch(text)
    try:
        value = loads(fence[1] if fence else text, object_pairs_hook=_unique_json_object,
                      parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("has_answer"), bool):
        return None
    if value["has_answer"] is False:
        return value
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None
    if "citations" in value and not isinstance(value["citations"], list):
        return None
    return value


def _coerce_index(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isascii() and stripped.isdigit():
            try:
                return int(stripped)
            except ValueError:
                return None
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
    visible_text = source.text.removesuffix("…") if source.text_truncated else source.text
    text = " ".join(visible_text.split())
    candidate = _clean(model_excerpt)
    excerpt = candidate if candidate and candidate in text else text
    return excerpt[:EXCERPT_CHARS].rstrip()


def _citation(source: _Source, item: Mapping[str, Any] | None) -> Citation:
    return Citation(
        index=source.index,
        title=source.title,
        source_type=source.source_type,
        source_url=source.source_url,
        published_date=source.published_date,
        excerpt=_excerpt(source, item.get("excerpt") if item is not None else None),
        author_role=source.author_role,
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
        index = _coerce_index(match.group(1))
        if index is not None and index in by_index:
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
    if raw is None or raw.get("has_answer") is not True:
        return GenerationResult(NO_DATA_TEXT, (), False)
    raw_answer = raw.get("answer")
    answer = raw_answer.strip() if isinstance(raw_answer, str) else ""
    if not answer:
        return GenerationResult(NO_DATA_TEXT, (), False)
    return _grounded(answer, _citation_items(raw), sources)


def default_llm(*, config: LLMConfig | None = None, trust_env: bool = True) -> LLM:
    """Build an OpenAI-compatible client from explicit settings or LLM_* variables."""
    if config is None:
        config = load_llm_config()
    if config.base_url is None:
        raise GenerationUnavailableError(
            "No LLM configured: pass llm=... or set LLM_BASE_URL"
        )
    endpoint = config.endpoint
    assert endpoint is not None

    def call(prompt: str) -> str:
        import httpx

        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        payload = {
            "model": config.model,
            "messages": split_prompt_messages(prompt),
            "temperature": config.temperature,
        }
        body = bytearray()
        options = {} if trust_env else {"trust_env": False}
        with httpx.stream(
            "POST", endpoint, json=payload, headers=headers, timeout=config.timeout, **options
        ) as response:
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise ValueError("Unsupported LLM response content encoding")
            for part in response.iter_raw():
                if len(body) + len(part) > _MAX_HTTP_RESPONSE_BYTES:
                    raise ValueError("LLM response body too large")
                body.extend(part)
        try:
            content = loads(body)["choices"][0]["message"]["content"]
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
    language: AnswerLanguage = "vi",
) -> GenerationResult:
    """Generate a grounded answer and validated citations from retrieval hits.

    Without a question or usable hits for the requested years, skips the model.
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
    no_data = GenerationResult(NO_DATA_BY_LANGUAGE[language], (), False)
    if not question or not sources:
        return no_data
    prompt, prompt_sources = _render_prompt(question, sources, max_hits, language=language)
    if not prompt_sources:
        return no_data
    model = llm if llm is not None else default_llm()
    raw = model(prompt)
    result = _normalize(_parse_json(raw) if isinstance(raw, str) else None, prompt_sources)
    return result if result.has_answer else no_data
