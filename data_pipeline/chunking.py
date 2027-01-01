"""Deterministic, typed UTF-8 JSONL chunking utilities for local/mock data."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.schema import SOURCE_STATUSES, Chunk, normalize_status

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_MIN_CHUNK_CHARS = 40

_CORE_FIELDS = frozenset({"chunk_id", "text", "status", "published_date", "metadata"})
_NONSPACE = re.compile(r"\S")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS

    def __post_init__(self) -> None:
        if not _is_int(self.chunk_size) or self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if not _is_int(self.chunk_overlap) or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be an integer with 0 <= chunk_overlap < chunk_size")
        if not _is_int(self.min_chunk_chars) or not 0 < self.min_chunk_chars <= self.chunk_size:
            raise ValueError(
                "min_chunk_chars must be an integer with 0 < min_chunk_chars <= chunk_size"
            )


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Load UTF-8 JSON objects, accepting an optional BOM and skipping blank lines."""
    text = Path(path).read_text(encoding="utf-8-sig")
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Line {line_no} must decode to a JSON object")
        records.append(value)
    return records


def _record_status(primary: object, fallback: object, label: str) -> str:
    """Mirror shared status precedence; reject a malformed or unknown selected value."""
    if primary is None or (isinstance(primary, str) and primary.strip().lower() in ("", "active")):
        value = fallback
    else:
        value = primary
    if value is None or isinstance(value, str):
        status = normalize_status(value)
        if status in SOURCE_STATUSES:
            return status
    raise ValueError(f"{label}: invalid status {value!r}; expected one of {SOURCE_STATUSES}")


def _record_to_chunk(record: Mapping[str, Any], index: int) -> Chunk:
    if not isinstance(record, Mapping):
        raise ValueError(f"Record {index} must be a mapping")

    chunk_id = record.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"Record {index} requires a non-empty string 'chunk_id'")

    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Record {index} ({chunk_id}) requires a non-empty string 'text'")

    nested = record.get("metadata")
    if nested is None:
        nested_metadata: dict[str, Any] = {}
    elif isinstance(nested, Mapping):
        nested_metadata = dict(nested)
    else:
        raise ValueError(f"Record {index} ({chunk_id}) 'metadata' must be an object")

    metadata: dict[str, Any] = dict(nested_metadata)
    for key, value in record.items():
        if key not in _CORE_FIELDS:
            metadata[key] = value

    status = _record_status(record.get("status"), metadata.get("status"), f"Record {index} ({chunk_id})")
    metadata["status"] = status

    top_published = record.get("published_date")
    if isinstance(top_published, str) and top_published.strip():
        published_date: str | None = top_published
        metadata["published_date"] = published_date
    else:
        nested_published = metadata.get("published_date")
        published_date = (
            nested_published
            if isinstance(nested_published, str) and nested_published.strip()
            else None
        )
        if isinstance(nested_published, str) and published_date is None:
            metadata.pop("published_date")

    return Chunk(
        chunk_id=chunk_id,
        text=text,
        status=status,
        published_date=published_date,
        metadata=metadata,
    )


def records_to_chunks(records: Sequence[Mapping[str, Any]]) -> list[Chunk]:
    """Preserve record order and canonicalize the selected status, rejecting unknown values."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        chunk = _record_to_chunk(record, index)
        if chunk.chunk_id in seen:
            raise ValueError(f"Duplicate chunk_id in source records: {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)
        chunks.append(chunk)
    return chunks


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _find_cut(
    text: str,
    start: int,
    limit: int,
    anchor: int,
    min_chars: int,
) -> int:
    """Prefer a natural boundary that covers new text and meets the trimmed minimum."""
    window = text[start:limit]
    candidates: list[int] = []

    idx = window.rfind("\n\n")
    if idx != -1:
        candidates.append(start + idx + 2)
    idx = window.rfind("\n")
    if idx != -1:
        candidates.append(start + idx + 1)
    for i in range(len(window) - 1, -1, -1):
        if window[i] in ".!?;…":
            nxt = window[i + 1] if i + 1 < len(window) else " "
            if nxt.isspace():
                candidates.append(start + i + 1)
                break
    for i in range(len(window) - 1, -1, -1):
        if window[i].isspace():
            candidates.append(start + i + 1)
            break

    for cut in candidates:
        if cut > anchor and len(text[start:cut].rstrip()) >= min_chars:
            return cut
    return limit


def _fit_window(text: str, anchor: int, size: int, min_chars: int) -> tuple[int, int] | None:
    """Find a minimum-sized window covering anchor by relaxing the desired overlap."""
    earliest = max(0, anchor - size + 1)
    latest_end = min(anchor + size, len(text))
    last_text = anchor
    window: tuple[int, int] | None = None
    for match in _NONSPACE.finditer(text, earliest, anchor + 1):
        start = match.start()
        min_end = start + min_chars - 1
        if last_text < min_end:
            end_match = _NONSPACE.search(text, min_end, latest_end)
            if end_match is None:
                break
            last_text = end_match.start()
        if last_text < start + size:
            window = start, min(start + size, len(text))
    return window


def split_text(text: str, config: ChunkingConfig) -> list[str]:
    """Split normalized text, adjusting overlap when needed to avoid short chunks."""
    if not isinstance(config, ChunkingConfig):
        raise ValueError("config must be a ChunkingConfig")
    if not isinstance(text, str):
        raise ValueError("text must be a string")

    normalized = _normalize_newlines(text).strip()
    if not normalized:
        return []
    return _split_normalized_text(normalized, config)


def _split_normalized_text(text: str, config: ChunkingConfig) -> list[str]:
    n = len(text)
    size = config.chunk_size
    overlap = config.chunk_overlap
    min_chars = config.min_chunk_chars
    if n <= size:
        return [text]

    # Reserve a tail that still meets the minimum after its leading whitespace is trimmed.
    tail_start = n - min_chars
    while text[tail_start].isspace():
        tail_start -= 1
    tail_cut = tail_start + overlap

    parts: list[str] = []
    covered_until = 0
    while (next_text := _NONSPACE.search(text, covered_until)) is not None:
        anchor = next_text.start()
        start = max(0, covered_until - overlap)
        # Preserve the requested overlap if its window reaches new non-whitespace text.
        first_text = _NONSPACE.search(text, start, anchor + 1)
        assert first_text is not None  # At least anchor is non-whitespace.
        start = first_text.start()
        limit = min(start + size, n)
        if limit <= anchor or len(text[start:limit].rstrip()) < min_chars:
            # A short tail or whitespace gap can require more or less overlap.
            window = _fit_window(text, anchor, size, min_chars)
            start, limit = window if window is not None else (anchor, min(anchor + size, n))
        boundary_anchor = max(anchor, start + overlap)
        if limit == n:
            cut = n
        else:
            if boundary_anchor < tail_cut < limit and len(text[start:tail_cut].rstrip()) >= min_chars:
                limit = tail_cut
            cut = _find_cut(text, start, limit, boundary_anchor, min_chars)
        parts.append(text[start:cut].rstrip())
        covered_until = cut

    return parts


def split_chunk(chunk: Chunk, config: ChunkingConfig) -> list[Chunk]:
    """Split a single Chunk into uniquely identified parts if it exceeds chunk_size."""
    if not isinstance(chunk, Chunk):
        raise ValueError("chunk must be a Chunk")
    if not isinstance(config, ChunkingConfig):
        raise ValueError("config must be a ChunkingConfig")
    if not isinstance(chunk.chunk_id, str) or not chunk.chunk_id.strip():
        raise ValueError("chunk_id must be a non-empty string")
    if not isinstance(chunk.text, str) or not chunk.text.strip():
        raise ValueError(f"Chunk {chunk.chunk_id} has blank text")

    if not isinstance(chunk.metadata, Mapping):
        raise ValueError(f"Chunk {chunk.chunk_id}: metadata must be a mapping")
    status = _record_status(chunk.status, chunk.metadata.get("status"), f"Chunk {chunk.chunk_id}")
    metadata = dict(chunk.metadata)
    if "status" in metadata:
        metadata["status"] = status
    nested_date = metadata.get("published_date")
    if isinstance(nested_date, str) and not nested_date.strip():
        metadata.pop("published_date")

    text = _normalize_newlines(chunk.text)
    if len(text) > config.chunk_size:
        text = text.strip()
    if len(text) <= config.chunk_size:
        if text == chunk.text and status == chunk.status and metadata == chunk.metadata:
            return [chunk]
        return [replace(chunk, text=text, status=status, metadata=metadata)]

    parts = _split_normalized_text(text, config)
    return [
        replace(
            chunk,
            chunk_id=f"{chunk.chunk_id}#part-{index:03d}",
            text=part,
            status=status,
            metadata={**metadata, "parent_chunk_id": chunk.chunk_id, "part_index": index},
        )
        for index, part in enumerate(parts, start=1)
    ]


def load_chunks(path: Path, *, config: ChunkingConfig | None = None) -> list[Chunk]:
    """Load chunks from a JSONL file; optionally split chunks using config."""
    chunks = records_to_chunks(load_jsonl_records(path))
    if config is None:
        return chunks
    result: list[Chunk] = []
    seen: set[str] = set()
    for chunk in chunks:
        for part in split_chunk(chunk, config):
            if part.chunk_id in seen:
                raise ValueError(f"Chunk ID collision after splitting: {part.chunk_id!r}")
            seen.add(part.chunk_id)
            result.append(part)
    return result
