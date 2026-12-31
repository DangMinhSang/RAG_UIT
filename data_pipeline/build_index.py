"""Load validated chunks and optionally build a local Chroma index.

Embeddings are always supplied by the caller; this module never loads an
embedding model and never accesses the network.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shared.schema import Chunk

if TYPE_CHECKING:
    from data_pipeline.chunking import ChunkingConfig

DEFAULT_INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "uit_chunks"
MOCK_CHUNKS_PATH = Path(__file__).resolve().parents[1] / "data" / "mock_chunks.jsonl"

_ALLOWED_STATUSES = frozenset({"active", "archived", "superseded"})
_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_DIGITS_RE = re.compile(r"\A[0-9]+\Z")
_MIN_YEAR = 1900
_MAX_YEAR = 2099
_MISSING_COLLECTION_ERRORS = ("NotFoundError", "InvalidCollectionException")


def validate_chunks(chunks: Sequence[Chunk]) -> None:
    """Reject chunks that cannot be safely written to the index."""
    if isinstance(chunks, (str, bytes)):
        raise ValueError("chunks must be a non-empty sequence of Chunk")
    try:
        rows = list(chunks)
    except TypeError as exc:
        raise ValueError("chunks must be a non-empty sequence of Chunk") from exc
    if not rows:
        raise ValueError("chunks must not be empty")

    seen_ids: set[str] = set()
    for index, chunk in enumerate(rows):
        chunk_id = chunk.chunk_id
        label = f"chunk {index} ({chunk_id!r})"

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{label}: chunk_id must be a non-empty string")
        if chunk_id in seen_ids:
            raise ValueError(f"{label}: duplicate chunk_id {chunk_id!r}")
        seen_ids.add(chunk_id)

        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise ValueError(f"{label}: text must not be blank")
        if chunk.status not in _ALLOWED_STATUSES:
            raise ValueError(
                f"{label}: status must be one of active, archived, superseded; got {chunk.status!r}"
            )
        if chunk.published_date is not None:
            _validate_published_date(chunk.published_date, f"{label} published_date")

        metadata = chunk.metadata
        if metadata is None:
            continue
        if not isinstance(metadata, Mapping):
            raise ValueError(f"{label}: metadata must be a mapping")
        metadata_date = metadata.get("published_date")
        if metadata_date is not None:
            _validate_published_date(metadata_date, f"{label} metadata published_date")
        _validate_effective_year(metadata.get("effective_year"), label)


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


def _validate_effective_year(value: Any, label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        raise ValueError(f"{label}: effective_year must be an integer year 1900-2099; got {value!r}")
    if isinstance(value, int):
        year = value
    elif isinstance(value, str) and _DIGITS_RE.match(value.strip()):
        year = int(value.strip())
    else:
        raise ValueError(f"{label}: effective_year must be an integer year 1900-2099; got {value!r}")
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        raise ValueError(f"{label}: effective_year must be between 1900 and 2099; got {value!r}")


def _metadata_value(value: Any) -> Any:
    """Convert a metadata value into something Chroma accepts."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True, default=str)
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if isinstance(value, (set, frozenset)):
        return json.dumps(sorted(value, key=str), ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _normalize_effective_year(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _DIGITS_RE.match(value.strip()):
        return int(value.strip())
    return _metadata_value(value)


def _to_chroma_metadata(chunk: Chunk) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    source = chunk.metadata if isinstance(chunk.metadata, Mapping) else {}
    for key, value in source.items():
        if value is None:
            continue
        if key == "effective_year":
            metadata[key] = _normalize_effective_year(value)
        else:
            metadata[key] = _metadata_value(value)
    if chunk.status is not None:
        metadata["status"] = chunk.status
    if chunk.published_date is not None:
        metadata["published_date"] = chunk.published_date
    return metadata


def to_index_records(chunks: Sequence[Chunk]) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Return Chroma-ready ``(ids, documents, metadatas)`` in chunk order."""
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for chunk in chunks:
        ids.append(chunk.chunk_id)
        documents.append(chunk.text)
        metadatas.append(_to_chroma_metadata(chunk))
    return ids, documents, metadatas


def load_index_chunks(
    path: Path = MOCK_CHUNKS_PATH, *, chunking_config: ChunkingConfig | None = None
) -> list[Chunk]:
    """Load validated chunks through the chunking module."""
    from data_pipeline import chunking

    return chunking.load_chunks(Path(path), config=chunking_config)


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
    chunks: Sequence[Chunk],
    embed_documents: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    *,
    path: Path = DEFAULT_INDEX_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 128,
) -> int:
    """Replace a Chroma collection with ``chunks`` and caller-supplied embeddings."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    validate_chunks(chunks)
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
