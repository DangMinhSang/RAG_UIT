"""Shared chunk contract and source-authority rules for UIT RAG retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse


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


def classify_forum_author(author_name: str) -> dict[str, str]:
    """Classify a forum.uit.edu.vn author by display name.

    Numeric names of 7-10 digits look like MSSV (student IDs): masked, community.
    Names containing letters are assumed to be lecturers/staff: medium_high.
    Anything else is unknown role: community.
    """
    name = (author_name or "").strip()
    if name.casefold() == "system":
        return {
            "author_role": "chua_ro",
            "authority_level": "community",
            "display_author": name,
        }
    if re.fullmatch(r"\d{7,10}", name):
        return {
            "author_role": "sinh_vien",
            "authority_level": "community",
            "display_author": f"Sinh viên ({name[:4]}****)",
        }
    if re.search(r"[a-zA-ZÀ-ỹ]", name):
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


def chunk_status(chunk: Chunk) -> str:
    """Normalized status of a chunk, falling back to ``metadata["status"]``."""
    raw: Any = chunk.status
    if not isinstance(raw, str) or not raw.strip():
        metadata = chunk.metadata
        raw = metadata.get("status") if isinstance(metadata, Mapping) else None
    return normalize_status(raw)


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
    elif isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        year = int(value)
    else:
        return None
    return year if 1900 <= year <= 2099 else None


def _url_host(url: str | None) -> str | None:
    """Hostname of an http(s) URL, lowercased and port-free; ``None`` if unusable."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or "\\" in url or "@" in url or any(ch.isspace() for ch in url):
        return None
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        host = parsed.hostname
    except ValueError:
        return None
    if not host:
        return None
    return host.rstrip(".").lower()


def _is_forum_host(host: str) -> bool:
    return host == _FORUM_HOST or host.endswith("." + _FORUM_HOST)


def _is_uit_official_host(host: str) -> bool:
    return host == _UIT_DOMAIN or host.endswith("." + _UIT_DOMAIN)


def _is_facebook_host(host: str) -> bool:
    return any(host == fb or host.endswith("." + fb) for fb in _FACEBOOK_HOSTS)


def _forum_authority(author_name: str | None, declared: str | None) -> str:
    if isinstance(author_name, str) and author_name.strip():
        return classify_forum_author(author_name)["authority_level"]
    return normalize_authority(declared) or "community"


def classify_source_authority(
    *,
    source_type: str | None,
    source_url: str | None,
    source_name: str | None = None,
    author_name: str | None = None,
    declared: str | None = None,
) -> str:
    """Classify source authority from URL, source type, author role and declared value.

    Rules (highest confidence first):
    - ``high``: official UIT documents/regulations on ``*.uit.edu.vn`` (PDF, daa, ctsv, student).
    - ``medium_high``: teacher/staff posts/comments on ``forum.uit.edu.vn``.
    - ``medium``: official UIT/department Facebook announcements.
    - ``low``: secondary websites, blogs, reference guides, unknown hosts/no URL.
    - ``community``: student/unknown-role authors on ``forum.uit.edu.vn``.

    A valid ``declared`` level is honored only when URL/source type/author cannot
    determine a level (e.g. a forum student is never overridden to ``high``).
    """
    host = _url_host(source_url)

    if host is not None:
        if _is_forum_host(host):
            return _forum_authority(author_name, declared)
        if _is_uit_official_host(host):
            return "high"
        if _is_facebook_host(host):
            return "medium"
        return "low"

    kind = source_type.strip().lower() if isinstance(source_type, str) else ""
    if kind == "forum":
        return _forum_authority(author_name, declared)
    if kind in _FACEBOOK_SOURCE_TYPES:
        return "medium"
    return normalize_authority(declared) or "low"


@dataclass(frozen=True, slots=True)
class Chunk:
    """Immutable retrieval chunk; positional order kept for backward compatibility."""

    chunk_id: str
    text: str
    status: str = "active"
    published_date: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
