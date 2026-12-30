"""Shared chunk contract for local retrieval."""

from dataclasses import dataclass, field
from typing import Any, Mapping


class IndexNotReadyError(RuntimeError):
    """The configured retrieval index is missing or has no searchable data."""


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    text: str
    status: str = "unknown"
    published_date: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
