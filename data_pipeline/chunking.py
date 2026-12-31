"""Deterministic, typed UTF-8 JSONL chunking utilities for local/mock data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.schema import Chunk

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_MIN_CHUNK_CHARS = 40

_CORE_FIELDS = frozenset({"chunk_id", "text", "status", "published_date", "metadata"})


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
    """Load a UTF-8 JSONL file into a list of JSON objects, skipping blank lines."""
    text = Path(path).read_text(encoding="utf-8")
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


def _coerce_status(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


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

    top_status = _coerce_status(record.get("status"))
    if top_status is not None:
        status = top_status
        metadata["status"] = status
    else:
        nested_status = _coerce_status(metadata.get("status"))
        status = nested_status if nested_status is not None else "active"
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

    return Chunk(
        chunk_id=chunk_id,
        text=text,
        status=status,
        published_date=published_date,
        metadata=metadata,
    )


def records_to_chunks(records: Sequence[Mapping[str, Any]]) -> list[Chunk]:
    """Convert JSONL-style records into Chunk objects, preserving record order."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        chunk = _record_to_chunk(record, index)
        if chunk.chunk_id in seen:
            raise ValueError(f"Duplicate chunk_id: {chunk.chunk_id}")
        seen.add(chunk.chunk_id)
        chunks.append(chunk)
    return chunks


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _find_cut(
    text: str,
    start: int,
    limit: int,
    min_cut: int,
    preferred_len: int,
) -> int:
    """Return an absolute cut position <= limit, preferring natural boundaries."""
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

    valid = [cut for cut in candidates if min_cut < cut <= limit]
    if not valid:
        return limit
    for cut in valid:
        if cut - start >= preferred_len:
            return cut
    return max(valid)


def split_text(text: str, config: ChunkingConfig) -> list[str]:
    """Split text into overlapping windows of at most config.chunk_size characters."""
    if not isinstance(config, ChunkingConfig):
        raise ValueError("config must be a ChunkingConfig")
    if not isinstance(text, str):
        raise ValueError("text must be a string")

    normalized = _normalize_text(text)
    if not normalized:
        return []
    n = len(normalized)
    size = config.chunk_size
    overlap = config.chunk_overlap
    min_chars = config.min_chunk_chars
    if n <= size:
        return [normalized]

    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        limit = min(start + size, n)
        if limit == n:
            cut = n
        else:
            cut = _find_cut(
                normalized, start, limit, start + overlap, max(min_chars, overlap + 1)
            )
            max_cut_for_tail = n + overlap - min_chars
            if cut > max_cut_for_tail and max_cut_for_tail > start + overlap:
                cut = _find_cut(
                    normalized,
                    start,
                    max_cut_for_tail,
                    start + overlap,
                    max(min_chars, overlap + 1),
                )

        span = (start, cut)
        if normalized[span[0]:span[1]].strip():
            spans.append(span)
        if cut >= n:
            break
        next_start = cut - overlap
        if next_start <= start:
            next_start = cut
        start = next_start

    # Avoid a tiny tail chunk by merging it into the previous span when it fits.
    while len(spans) > 1:
        tail_start, tail_end = spans[-1]
        prev_start = spans[-2][0]
        if len(normalized[tail_start:tail_end].strip()) >= min_chars:
            break
        if n - prev_start <= size:
            spans[-2:] = [(prev_start, n)]
        break

    return [normalized[s:e].strip() for s, e in spans]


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

    if len(chunk.text.strip()) <= config.chunk_size:
        return [chunk]

    parts = split_text(chunk.text, config)
    if len(parts) <= 1:
        return [chunk]

    results: list[Chunk] = []
    for index, part in enumerate(parts, start=1):
        metadata = dict(chunk.metadata)
        metadata["parent_chunk_id"] = chunk.chunk_id
        metadata["part_index"] = index
        results.append(
            Chunk(
                chunk_id=f"{chunk.chunk_id}#part-{index:03d}",
                text=part,
                status=chunk.status,
                published_date=chunk.published_date,
                metadata=metadata,
            )
        )
    return results


def load_chunks(path: Path, *, config: ChunkingConfig | None = None) -> list[Chunk]:
    """Load chunks from a JSONL file; optionally split chunks using config."""
    chunks = records_to_chunks(load_jsonl_records(path))
    if config is None:
        return chunks
    result: list[Chunk] = []
    for chunk in chunks:
        result.extend(split_chunk(chunk, config))
    return result
