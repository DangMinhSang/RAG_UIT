"""Load validated chunks and optionally build a local Chroma index.

Embeddings are always supplied by the caller; this module never loads an
embedding model and never accesses the network.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from shared.schema import SOURCE_STATUSES, Chunk, chunk_status

if TYPE_CHECKING:
    from data_pipeline.chunking import ChunkingConfig

DEFAULT_INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "uit_chunks"
MOCK_CHUNKS_PATH = Path(__file__).resolve().parents[1] / "data" / "mock_chunks.jsonl"

_MetadataScalar: TypeAlias = str | bool | int | float
_JsonValue: TypeAlias = _MetadataScalar | None | list["_JsonValue"] | dict[str, "_JsonValue"]
_IndexMetadata: TypeAlias = dict[str, _MetadataScalar]
_IndexRecords: TypeAlias = tuple[list[str], list[str], list[_IndexMetadata]]
_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_DIGITS_RE = re.compile(r"\A[0-9]+\Z")
_MIN_YEAR = 1900
_MAX_YEAR = 2099
_MISSING_COLLECTION_ERRORS = ("NotFoundError", "InvalidCollectionException")


def _chunk_rows(chunks: Iterable[Chunk]) -> list[Chunk]:
    if isinstance(chunks, (str, bytes, Mapping)):
        raise ValueError("chunks must be a non-empty iterable of Chunk")
    try:
        return list(chunks)
    except TypeError as exc:
        raise ValueError("chunks must be a non-empty iterable of Chunk") from exc


def validate_chunks(chunks: Iterable[Chunk]) -> None:
    """Reject chunks that cannot be safely written to the index."""
    _validated_metadatas(_chunk_rows(chunks))


def _validated_metadatas(rows: Sequence[Chunk]) -> list[_IndexMetadata]:
    if not rows:
        raise ValueError("chunks must not be empty")

    seen_ids: set[str] = set()
    metadatas: list[_IndexMetadata] = []
    for index, chunk in enumerate(rows):
        if not isinstance(chunk, Chunk):
            raise ValueError(f"chunk {index}: expected Chunk, got {type(chunk).__name__}")
        chunk_id = chunk.chunk_id
        label = f"chunk {index} ({chunk_id!r})"

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{label}: chunk_id must be a non-empty string")
        if chunk_id in seen_ids:
            raise ValueError(f"{label}: duplicate chunk_id {chunk_id!r}")
        seen_ids.add(chunk_id)

        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise ValueError(f"{label}: text must not be blank")
        if chunk.published_date is not None:
            _validate_published_date(chunk.published_date, f"{label} published_date")
        metadatas.append(_to_chroma_metadata(chunk, label))
    return metadatas


def _validate_published_date(value: Any, label: str) -> None:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise ValueError(f"{label} must be an ISO date in YYYY-MM-DD form: {value!r}")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{label} must be an ISO date in YYYY-MM-DD form (invalid calendar date): {value!r}"
        ) from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{label} must be an ISO date in YYYY-MM-DD form: {value!r}")


def _validated_effective_year(value: object, label: str) -> int | None:
    if value is None:
        return None
    year = 0
    if isinstance(value, int) and not isinstance(value, bool):
        year = value
    elif isinstance(value, str) and _DIGITS_RE.match(value.strip()):
        digits = value.strip().lstrip("0")
        if len(digits) == 4:
            year = int(digits)
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        raise ValueError(f"{label}: effective_year must be an integer year 1900-2099; got {value!r}")
    return year


def _json_metadata(value: object, label: str, containers: set[int]) -> _JsonValue:
    """Validate and convert metadata to JSON-compatible values recursively."""
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{label} must be finite: {value!r}")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if not isinstance(value, (Mapping, list, tuple, set, frozenset)):
        raise ValueError(f"{label}: unsupported metadata type {type(value).__name__}")

    identity = id(value)
    if identity in containers:
        raise ValueError(f"{label}: circular metadata")
    containers.add(identity)
    try:
        if isinstance(value, Mapping):
            result: dict[str, _JsonValue] = {}
            for key, item in value.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{label}: metadata keys must be non-empty strings: {key!r}")
                result[key] = _json_metadata(item, f"{label}.{key}", containers)
            return result
        items = [_json_metadata(item, f"{label}[{i}]", containers) for i, item in enumerate(value)]
        if isinstance(value, (set, frozenset)):
            items.sort(key=lambda item: (str(item), _serialize_metadata(item)))
        return items
    finally:
        containers.remove(identity)


def _serialize_metadata(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _to_chroma_metadata(chunk: Chunk, label: str) -> _IndexMetadata:
    source = chunk.metadata if chunk.metadata is not None else {}
    if not isinstance(source, Mapping):
        raise ValueError(f"{label}: metadata must be a mapping")

    raw_status = chunk.status
    if not isinstance(raw_status, str):
        raise ValueError(f"{label}: status must be a string; got {raw_status!r}")
    status = chunk_status(chunk)
    nested_status = source.get("status")
    if raw_status.strip().lower() in ("", "active") and nested_status is not None:
        if not isinstance(nested_status, str) or status not in SOURCE_STATUSES:
            raise ValueError(f"{label}: invalid metadata status {nested_status!r}")
    elif status not in SOURCE_STATUSES:
        raise ValueError(f"{label}: status must be one of {SOURCE_STATUSES}; got {raw_status!r}")

    metadata_date = source.get("published_date")
    if metadata_date is not None:
        _validate_published_date(metadata_date, f"{label} metadata published_date")
    year = _validated_effective_year(source.get("effective_year"), label)

    values = _json_metadata(source, f"{label} metadata", set())
    assert isinstance(values, dict)  # The source is a mapping.
    metadata: _IndexMetadata = {}
    for key, value in values.items():
        if value is not None:
            metadata[key] = _serialize_metadata(value) if isinstance(value, (dict, list)) else value
    if year is not None:
        metadata["effective_year"] = year
    metadata["status"] = status
    if chunk.published_date is not None:
        metadata["published_date"] = chunk.published_date
    return metadata


def to_index_records(chunks: Iterable[Chunk]) -> _IndexRecords:
    """Validate chunks and return Chroma-ready records in input order."""
    rows = _chunk_rows(chunks)
    metadatas = _validated_metadatas(rows)
    return [chunk.chunk_id for chunk in rows], [chunk.text for chunk in rows], metadatas


def load_index_chunks(
    path: Path = MOCK_CHUNKS_PATH, *, chunking_config: ChunkingConfig | None = None
) -> list[Chunk]:
    """Load validated chunks through the chunking module."""
    from data_pipeline import chunking

    rows = chunking.load_chunks(Path(path), config=chunking_config)
    _validated_metadatas(rows)
    return rows


def _validated_embeddings(vectors: Any, expected: int) -> list[list[float]]:
    if isinstance(vectors, (str, bytes, Mapping)):
        raise ValueError("embed_documents must return one vector per text")
    try:
        rows = list(vectors)
    except TypeError as exc:
        raise ValueError("embed_documents must return one vector per text") from exc
    if len(rows) != expected:
        raise ValueError(
            f"embed_documents returned {len(rows)} vectors for {expected} texts"
        )

    result: list[list[float]] = []
    dimension: int | None = None
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes, Mapping)):
            raise ValueError(f"Embedding {index} must be a sequence of numbers")
        try:
            values = list(row)
        except TypeError as exc:
            raise ValueError(f"Embedding {index} must be a sequence of numbers") from exc
        if not values:
            raise ValueError(f"Embedding {index} must not be empty")
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise ValueError("Embedding vectors must all have the same length")
        converted: list[float] = []
        for value in values:
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Embedding {index} contains a non-numeric value") from exc
            if not isfinite(number):
                raise ValueError(f"Embedding {index} contains a non-finite value")
            converted.append(number)
        result.append(converted)
    return result


def _is_missing_collection_error(exc: BaseException, chromadb: Any) -> bool:
    errors = getattr(chromadb, "errors", None)
    for label in _MISSING_COLLECTION_ERRORS:
        cls = getattr(errors, label, None)
        if isinstance(cls, type) and isinstance(exc, cls):
            return True
    return False


def build_index(
    chunks: Iterable[Chunk],
    embed_documents: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    *,
    path: Path = DEFAULT_INDEX_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 128,
) -> int:
    """Replace a Chroma collection with ``chunks`` and caller-supplied embeddings."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    ids, documents, metadatas = to_index_records(chunks)

    embeddings: list[list[float]] = []
    dimension: int | None = None
    for start in range(0, len(ids), batch_size):
        batch_texts = documents[start : start + batch_size]
        batch_vectors = _validated_embeddings(embed_documents(batch_texts), len(batch_texts))
        batch_dimension = len(batch_vectors[0])
        if dimension is None:
            dimension = batch_dimension
        elif batch_dimension != dimension:
            raise ValueError("Embedding vectors must all have the same length across batches")
        embeddings.extend(batch_vectors)

    import chromadb

    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(name=collection_name)
    except Exception as exc:
        if not _is_missing_collection_error(exc, chromadb):
            raise
    collection = client.create_collection(name=collection_name, embedding_function=None)

    total = 0
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        collection.add(
            ids=ids[start:stop],
            documents=documents[start:stop],
            embeddings=embeddings[start:stop],
            metadatas=metadatas[start:stop],
        )
        total += stop - start if stop <= len(ids) else len(ids) - start
    return total


build_chroma_index = build_index
prepare_index_records = to_index_records
