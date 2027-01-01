"""Shared chunk contract and source-authority rules for UIT RAG retrieval."""

from __future__ import annotations

import re
import unicodedata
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


@dataclass(frozen=True, slots=True)
class Chunk:
    """Immutable retrieval chunk; positional order kept for backward compatibility."""

    chunk_id: str
    text: str
    status: str = "active"
    published_date: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
