"""Shared chunk contract and source-authority rules for UIT RAG retrieval.

The retrieval layer uses a lenient immutable :class:`Chunk` dataclass. The
offline pipeline validates records against the strict Pydantic contract via
``Chunk.model_validate`` / strict keyword construction and serializes with
``Chunk.model_dump()``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Mapping
from urllib.parse import urlparse
from pydantic import BaseModel, ConfigDict, Field, field_validator


class IndexNotReadyError(RuntimeError):
    """The configured retrieval index is missing or has no searchable data."""


# Confidence levels, highest first. ``AUTHORITY_ORDER`` ranks them for sorting.
AUTHORITY_LEVELS = ("high", "medium_high", "medium", "low", "community")
AUTHORITY_ORDER: dict[str, int] = {
    "high": 4,
    "medium_high": 3,
    "medium": 2,
    "low": 1,
    "community": 0,
}

# Lifecycle states a source/chunk can be in.
SOURCE_STATUSES = ("active", "archived", "superseded")

# Legacy status values mapped onto the new model.
_LEGACY_STATUSES = {"current": "active"}

_FORUM_HOST = "forum.uit.edu.vn"
_UIT_DOMAIN = "uit.edu.vn"
_FACEBOOK_HOSTS = ("facebook.com", "fb.com")
_FACEBOOK_SOURCE_TYPES = {"facebook", "facebook_post"}
_FORUM_PLACEHOLDERS = {
    "thành viên", "thanh vien", "khách", "khach", "khách vãng lai",
    "guest", "anonymous", "ẩn danh", "an danh", "member", "unknown",
}
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_MAX_SOURCE_URL_CHARS = 8192


def mask_forum_student_id(name: str) -> str | None:
    """Mask decimal student IDs in bare names or student display labels."""
    folded = " ".join(unicodedata.normalize("NFKC", name).casefold().split())
    match = re.fullmatch(r"(\d{7,10})|sinh viên *\( *(\d{7,10}) *\)", folded)
    if match is not None:
        digits = match[1] or match[2]
        prefix = "".join(str(unicodedata.decimal(char)) for char in digits[:4])
        return f"Sinh viên ({prefix}****)"
    if re.fullmatch(r"sinh viên \([0-9]{4}\*{4}\)", folded):
        return name
    if re.match(r"sinh viên\b.*\d", folded):
        return "Sinh viên"
    return None


def classify_forum_author(author_name: object) -> dict[str, str]:
    """Classify a forum.uit.edu.vn author by display name, not verified identity.

    Mask 7–10 decimal digits for privacy, but infer student role only from a
    bare ASCII ID. System names and placeholders stay community.
    """
    name = author_name.strip() if isinstance(author_name, str) else ""
    masked = mask_forum_student_id(name)
    if masked is not None:
        return {
            "author_role": "sinh_vien" if re.fullmatch(r"[0-9]{7,10}", name) else "chua_ro",
            "authority_level": "community",
            "display_author": masked,
        }
    key = " ".join(unicodedata.normalize("NFC", name.casefold()).split())
    untrusted = key in _FORUM_PLACEHOLDERS or re.match(r"system(?:[\W_]|$)", key)
    if not untrusted and any(ch.isalpha() for ch in name):
        return {
            "author_role": "giang_vien_can_bo",
            "authority_level": "medium_high",
            "display_author": name,
        }
    return {
        "author_role": "chua_ro",
        "authority_level": "community",
        "display_author": name or "Thành viên",
    }


def normalize_authority(value: Any) -> str | None:
    """Return the canonical authority level, or ``None`` if not an exact known level."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned if cleaned in AUTHORITY_LEVELS else None


def normalize_status(value: Any) -> str:
    """Normalize a source/chunk status. Legacy ``current`` and empty map to ``active``."""
    if not isinstance(value, str):
        return "active"
    cleaned = value.strip().lower()
    if not cleaned:
        return "active"
    return _LEGACY_STATUSES.get(cleaned, cleaned)


def resolve_chunk_status(primary: object, nested: object, *, location: str | None = None) -> str:
    """Resolve both fields conservatively. Ingestion supplies a safe diagnostic location."""
    rank = 0
    for field, value in (("status", primary), ("metadata.status", nested)):
        if value is None and field == "metadata.status":
            continue
        status = normalize_status(value) if isinstance(value, str) else "invalid"
        if status not in SOURCE_STATUSES:
            if location is not None:
                raise ValueError(
                    f"{location}: {field} must be blank, current, or one of "
                    f"{SOURCE_STATUSES}; received type {type(value).__name__}"
                )
            return "invalid"
        rank = max(rank, SOURCE_STATUSES.index(status))
    return SOURCE_STATUSES[rank]


def chunk_status(chunk: Chunk) -> str:
    """Return the most restrictive status or an ineligible marker for invalid input."""
    metadata = chunk.metadata
    nested = metadata.get("status") if isinstance(metadata, Mapping) else None
    return resolve_chunk_status(chunk.status, nested)


def chunk_effective_year(chunk: Chunk) -> int | None:
    """Effective year from ``metadata["effective_year"]`` (1900..2099), else ``None``.

    Never inferred from ``published_date``.
    """
    metadata = chunk.metadata
    if not isinstance(metadata, Mapping):
        return None
    value = metadata.get("effective_year")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        year = value
    elif isinstance(value, str):
        digits = value.strip()
        if not re.fullmatch(r"[0-9]+", digits):
            return None
        digits = digits.lstrip("0")
        if len(digits) != 4:
            return None
        year = int(digits)
    else:
        return None
    return year if 1900 <= year <= 2099 else None


def source_url_host(url: str | None) -> str | None:
    """Return a normalized HTTP(S) host without its port, or ``None`` if unusable.

    Require ASCII in the URL authority (use an ASCII A-label for an IDN).
    Keep brackets on IP literals so they cannot be mistaken for DNS names.
    """
    if not isinstance(url, str) or not 0 < len(url) <= _MAX_SOURCE_URL_CHARS or "\\" in url:
        return None
    # Reject characters the parser might silently strip.
    if any(ch.isspace() or ord(ch) < 32 or ch == "\x7f" for ch in url):
        return None
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc.isascii():
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        host = parsed.hostname
        if not host:
            return None
        _ = parsed.port  # Access validates port syntax and range.
        if "[" in parsed.netloc or "]" in parsed.netloc:
            # Older Python versions accept stray text around a bracketed host.
            if not re.fullmatch(r"\[[^\[\]]+\](?::[0-9]*)?", parsed.netloc):
                return None
            return f"[{host}]"
        dns_host = host.removesuffix(".")
    except ValueError:
        return None
    if len(dns_host) > 253 or not all(_DNS_LABEL.fullmatch(label) for label in dns_host.split(".")):
        return None
    return dns_host


def _is_forum_host(host: str) -> bool:
    return host == _FORUM_HOST or host.endswith("." + _FORUM_HOST)


def _is_uit_official_host(host: str) -> bool:
    return host == _UIT_DOMAIN or host.endswith("." + _UIT_DOMAIN)


def _is_facebook_host(host: str) -> bool:
    return any(host == fb or host.endswith("." + fb) for fb in _FACEBOOK_HOSTS)


def classify_source_authority(
    *,
    source_type: str | None,
    source_url: str | None,
    source_name: str | None = None,
    author_name: str | None = None,
    declared: str | None = None,
) -> str:
    """Classify by URL first, then by type if ``source_url`` is ``None``.

    Forum authority always comes from its author. Other UIT hosts are ``high``,
    Facebook hosts are ``medium`` and other valid hosts are ``low``.
    Rejected URLs and forum records without a URL stay ``community``.
    A valid ``declared`` level is used only without a URL and for types other
    than forum or Facebook.
    """
    if source_url is not None:
        host = source_url_host(source_url)
        if host is None:
            return "community"
        if _is_forum_host(host):
            return classify_forum_author(author_name)["authority_level"]
        if _is_uit_official_host(host):
            return "high"
        if _is_facebook_host(host):
            return "medium"
        return "low"

    kind = source_type.strip().lower() if isinstance(source_type, str) else ""
    if kind == "forum":
        return "community"
    if kind in _FACEBOOK_SOURCE_TYPES:
        return "medium"
    return normalize_authority(declared) or "low"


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
    "status",
    "effective_year",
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
        y, m, d = (int(x) for x in value.split("-"))
        date(y, m, d)
        return True
    except Exception:
        return False


class _ChunkContract(BaseModel):
    """Strict Pydantic v2 schema for one line of the offline pipeline."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    chunk_id: str = Field(..., description="Stable hash (hex) of source_url + chunk_index - used for incremental upsert.")
    text: str = Field(..., min_length=1, description="Chunk text, including the Context Injection prefix.")
    source_type: Literal["pdf", "web", "facebook"] = Field(..., description='"pdf" | "web" | "facebook"')
    source_url: str = Field(..., min_length=8, description="Canonical URL of the source document")
    title: str = Field(..., min_length=1, description="Document title")
    published_date: str = Field("", description="ISO date YYYY-MM-DD, or '' when unknown")
    category: str = Field("", description="Top-level topic category, e.g. 'Quy che - Van ban'")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Extra chunk metadata")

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
        parts = urlparse(v)
        if not parts.netloc:
            raise ValueError(f"source_url must include a host, got {v!r}")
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
            return unicodedata.normalize("NFC", v)
        return v

    @field_validator("metadata")
    @classmethod
    def _check_metadata(cls, v: dict[str, Any]) -> dict[str, Any]:
        import json
        try:
            json.dumps(v, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata is not JSON-serialisable: {exc}") from exc
        return v


_ChunkContract.model_rebuild()

#: Fully-qualified collection name used by the dense vector store.
COLLECTION_NAME_DEFAULT = "uit_rag"


@dataclass(frozen=True, slots=True, init=False)
class Chunk:
    """Immutable retrieval chunk with a strict pipeline validation bridge.

    Positional construction keeps the historical five fields:
    ``(chunk_id, text, status, published_date, metadata)``. Supplying any
    pipeline-only keyword field (``source_type``, ``source_url``, ``title``,
    or a non-empty ``category``) switches to strict validation and raises
    ``pydantic.ValidationError`` on invalid data. ``Chunk.model_validate()``
    always validates strictly and ``model_dump()`` returns the pipeline JSON.
    """

    chunk_id: str
    text: str
    status: str = "active"
    published_date: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source_type: str | None = None
    source_url: str | None = None
    title: str | None = None
    category: str = ""

    def __init__(
        self,
        chunk_id: str,
        text: str,
        status: str = "active",
        published_date: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        source_type: str | None = None,
        source_url: str | None = None,
        title: str | None = None,
        category: str = "",
    ) -> None:
        strict = (
            source_type is not None
            or source_url is not None
            or title is not None
            or category != ""
        )
        if strict:
            contract = _ChunkContract(
                chunk_id=chunk_id,
                text=text,
                source_type=source_type,
                source_url=source_url,
                title=title,
                published_date="" if published_date is None else published_date,
                category=category,
                metadata={} if metadata is None else dict(metadata),
            )
            object.__setattr__(self, "chunk_id", contract.chunk_id)
            object.__setattr__(self, "text", contract.text)
            object.__setattr__(self, "status", status)
            object.__setattr__(self, "published_date", contract.published_date)
            object.__setattr__(self, "metadata", contract.metadata)
            object.__setattr__(self, "source_type", contract.source_type)
            object.__setattr__(self, "source_url", contract.source_url)
            object.__setattr__(self, "title", contract.title)
            object.__setattr__(self, "category", contract.category)
            return
        object.__setattr__(self, "chunk_id", chunk_id)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "published_date", published_date)
        object.__setattr__(self, "metadata", {} if metadata is None else metadata)
        object.__setattr__(self, "source_type", None)
        object.__setattr__(self, "source_url", None)
        object.__setattr__(self, "title", None)
        object.__setattr__(self, "category", "")

    @classmethod
    def model_validate(cls, obj: Any) -> "Chunk":
        """Validate a pipeline mapping strictly; returns a :class:`Chunk`."""
        if isinstance(obj, Chunk):
            data = {
                "chunk_id": obj.chunk_id,
                "text": obj.text,
                "source_type": obj.source_type,
                "source_url": obj.source_url,
                "title": obj.title,
                "published_date": "" if obj.published_date is None else obj.published_date,
                "category": obj.category,
                "metadata": dict(obj.metadata) if isinstance(obj.metadata, Mapping) else obj.metadata,
            }
        else:
            data = obj
        contract = _ChunkContract.model_validate(data)
        return cls(
            chunk_id=contract.chunk_id,
            text=contract.text,
            status="active",
            published_date=contract.published_date,
            metadata=contract.metadata,
            source_type=contract.source_type,
            source_url=contract.source_url,
            title=contract.title,
            category=contract.category,
        )

    def model_dump(self) -> dict[str, Any]:
        """Serialize in the pipeline JSON field order."""
        metadata = dict(self.metadata) if isinstance(self.metadata, Mapping) else self.metadata
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "title": self.title,
            "published_date": "" if self.published_date is None else self.published_date,
            "category": self.category,
            "metadata": metadata,
        }


__all__ = [
    "AUTHORITY_LEVELS",
    "AUTHORITY_ORDER",
    "CHUNK_ID_RE",
    "COLLECTION_NAME_DEFAULT",
    "Chunk",
    "DATE_RE",
    "IndexNotReadyError",
    "KNOWN_METADATA_KEYS",
    "SOURCE_STATUSES",
    "SourceType",
    "chunk_effective_year",
    "chunk_status",
    "classify_forum_author",
    "classify_source_authority",
    "is_nfc",
    "is_valid_iso_date",
    "mask_forum_student_id",
    "normalize_authority",
    "normalize_status",
    "resolve_chunk_status",
    "source_url_host",
]
