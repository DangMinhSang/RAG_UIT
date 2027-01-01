"""Shared data contract between Người A (data pipeline) and Người B (retrieval/app).

A single :class:`Chunk` is one line of ``data/processed/chunks.jsonl`` and one
record of the dense vector store (collection ``uit_rag``).

Design notes
------------
* ``chunk_id`` is a *stable* hash of ``source_url`` + ``chunk_index`` so that the
  dense index can be updated incrementally (re-running the pipeline re-uses the
  same ids and only embeds new chunks).
* ``text`` already contains the *Context Injection* prefix
  (``[Văn bản: ... ] ...``) so it can be embedded and shown as-is.
* ``published_date`` is either an ISO date ``YYYY-MM-DD`` or an empty string
  when the source does not expose a publication date.
* ``metadata`` holds optional, chunk-level extra fields. Known keys:
  ``doc_id``, ``chunk_index``, ``chunk_total``, ``so_quyet_dinh``, ``chuong``,
  ``dieu``, ``khoan``, ``author``, ``platform``, ``video_id``, ``post_id``,
  ``page``, ``portal``, ``source_file``, ``has_table``, ``token_count``,
  ``content_hash``.  Consumers must tolerate missing keys.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SourceType = Literal["pdf", "web", "facebook"]

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CHUNK_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")

#: Known metadata keys (documentation only – ``metadata`` is an open dict).
KNOWN_METADATA_KEYS = (
    "doc_id",
    "chunk_index",
    "chunk_total",
    "so_quyet_dinh",
    "chuong",
    "dieu",
    "khoan",
    "author",
    "platform",
    "video_id",
    "post_id",
    "page",
    "portal",
    "source_file",
    "has_table",
    "token_count",
    "content_hash",
)


def is_nfc(text: str) -> bool:
    """Return True when *text* is already in Unicode NFC form."""
    return text == unicodedata.normalize("NFC", text)


def is_valid_iso_date(value: str) -> bool:
    """Return True when *value* is an empty string or a real ``YYYY-MM-DD`` date."""
    if value == "":
        return True
    if not DATE_RE.match(value):
        return False
    try:
        from datetime import date

        y, m, d = (int(x) for x in value.split("-"))
        date(y, m, d)
        return True
    except Exception:
        return False


class Chunk(BaseModel):
    """One retrievable chunk (line of ``data/processed/chunks.jsonl``)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    chunk_id: str = Field(
        ...,
        description="Stable hash (hex) of source_url + chunk_index – used for incremental upsert.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Chunk text, already including the Context Injection prefix.",
    )
    source_type: SourceType = Field(..., description='"pdf" | "web" | "facebook"')
    source_url: str = Field(..., min_length=8, description="Canonical URL of the source document")
    title: str = Field(..., min_length=1, description="Document title")
    published_date: str = Field(
        "", description="ISO date YYYY-MM-DD, or '' when unknown"
    )
    category: str = Field("", description="Top-level topic category, e.g. 'Quy chế - Văn bản'")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Extra chunk metadata")

    # ------------------------------------------------------------------ validators
    @field_validator("chunk_id")
    @classmethod
    def _check_chunk_id(cls, v: str) -> str:
        if not CHUNK_ID_RE.match(v):
            raise ValueError(f"chunk_id must be 16-64 lowercase hex chars, got {v!r}")
        return v

    @field_validator("source_url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"source_url must start with http(s)://, got {v!r}")
        return v

    @field_validator("published_date")
    @classmethod
    def _check_date(cls, v: str) -> str:
        v = (v or "").strip()
        if not is_valid_iso_date(v):
            raise ValueError(f"published_date must be '' or YYYY-MM-DD, got {v!r}")
        return v

    @field_validator("text", "title", "category")
    @classmethod
    def _check_nfc(cls, v: str) -> str:
        if not is_nfc(v):
            # Normalise silently: the contract says every text must be NFC.
            return unicodedata.normalize("NFC", v)
        return v

    @field_validator("metadata")
    @classmethod
    def _check_metadata(cls, v: dict[str, Any]) -> dict[str, Any]:
        # metadata must be JSON-serialisable scalars / lists / dicts (no NaN, no objects)
        import json

        try:
            json.dumps(v, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ValueError(f"metadata is not JSON-serialisable: {exc}") from exc
        return v


#: Explicit rebuild so the forward refs (``SourceType``) resolve even when the module is
#: loaded outside ``sys.modules`` (e.g. via ``importlib.util.spec_from_file_location``).
Chunk.model_rebuild()

#: Fully-qualified collection name used by the dense vector store.
COLLECTION_NAME_DEFAULT = "uit_rag"

__all__ = [
    "Chunk",
    "SourceType",
    "KNOWN_METADATA_KEYS",
    "DATE_RE",
    "CHUNK_ID_RE",
    "is_nfc",
    "is_valid_iso_date",
    "COLLECTION_NAME_DEFAULT",
]
