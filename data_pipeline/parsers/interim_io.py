"""I/O dùng chung cho các parser Bước 2: đọc manifest raw, ghi interim doc + fragment manifest.

Hợp đồng đầy đủ: ``data_pipeline/INTERIM_CONTRACT.md``.

Cấu trúc ``data/interim/``::

    data/interim/
    ├── manifest_interim.jsonl      # chốt cuối (run_all gộp từ các fragment)
    ├── _manifest_pdf.jsonl         # fragment do parse_pdf ghi
    ├── _manifest_web.jsonl         # fragment do parse_web ghi
    ├── _manifest_social.jsonl      # fragment do parse_social ghi
    ├── _manifest_facebook.jsonl    # fragment do parse_facebook ghi
    ├── pdfs/<stem>.json
    ├── web/<stem>.json
    ├── social/<...>.json
    ├── facebook/<post_id>.json
    └── ocr_review.log
"""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

from shared.config import INTERIM_DIR, RAW_DIR
from data_pipeline.parsers.normalize import doc_id_for_url, normalize_text, to_nfc

logger = logging.getLogger(__name__)

#: raw_kind (cột source_kind trong manifest.csv) → source_type trong shared.schema.Chunk
RAW_KIND_TO_SOURCE_TYPE = {
    "pdf": "pdf",
    "web": "web",
    "social": "web",  # social là trang web (YouTube/TikTok/Instagram/Facebook MD)
    "facebook": "facebook",
}

MANIFEST_FRAGMENTS = {
    "pdf": "_manifest_pdf.jsonl",
    "web": "_manifest_web.jsonl",
    "social": "_manifest_social.jsonl",
    "facebook": "_manifest_facebook.jsonl",
}


# --------------------------------------------------------------------------- raw manifest


def load_raw_manifest(raw_dir: Path | None = None) -> list[dict[str, str]]:
    """Đọc ``data/raw/manifest.csv`` → list[dict] (giữ mọi cột; thêm cột chuẩn hoá)."""
    raw_dir = Path(raw_dir or RAW_DIR)
    path = raw_dir / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu {path}. Chạy trước: python -m data_pipeline.stage_raw"
        )
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if not (r.get("source_kind") or "").strip():
            fn = str(r.get("file_name", ""))
            r["source_kind"] = (
                "web" if fn.startswith("web/") or fn.startswith("social/")
                else "pdf" if fn.startswith("pdfs/")
                else "facebook" if fn.startswith("facebook/")
                else "web"
            )
        r.setdefault("title", "")
        r.setdefault("portal", "")
        r.setdefault("source_dataset", "")
        r.setdefault("platform", "")
        r.setdefault("social_group", "")
        r.setdefault("post_id", "")
    return rows


def iter_rows(rows: Iterable[dict], source_kind: str) -> Iterator[dict]:
    for r in rows:
        if (r.get("source_kind") or "").strip() == source_kind:
            yield r


def is_social_web_row(row: dict) -> bool:
    """True nếu row web thuộc nhóm social (file .md trong data/raw/social/)."""
    return (row.get("portal") == "social") or str(row.get("file_name", "")).startswith("social/")


# --------------------------------------------------------------------------- interim doc io


def interim_path(interim_rel: str, interim_dir: Path | None = None) -> Path:
    interim_dir = Path(interim_dir or INTERIM_DIR)
    return interim_dir / interim_rel


def _nfc_fields(obj: dict[str, Any]) -> dict[str, Any]:
    """Đưa mọi trường text trong payload interim về Unicode NFC (title/text/author/category...)."""
    for k in ("title", "category", "source_url", "author", "platform"):
        v = obj.get(k)
        if isinstance(v, str) and v:
            obj[k] = to_nfc(v)
    for s in obj.get("sections") or []:
        for k in ("title", "text", "author", "url", "kind"):
            v = s.get(k)
            if isinstance(v, str) and v:
                s[k] = to_nfc(v)
    return obj


def write_interim_doc(interim_rel: str, payload: dict[str, Any], interim_dir: Path | None = None) -> Path:
    """Ghi 1 file JSON interim (UTF-8, ensure_ascii=False, idempotent). Text luôn được đưa về NFC."""
    payload = _nfc_fields(payload)
    p = interim_path(interim_rel, interim_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=None, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, p)
    return p


def make_doc(
    *,
    source_type: str,
    source_url: str,
    title: str,
    published_date: str,
    category: str,
    sections: list[dict],
    platform: str = "",
    social_group: str = "",
    meta: dict | None = None,
) -> dict[str, Any]:
    """Tạo payload doc interim đúng hợp đồng (``sections`` đã được tạo bằng ``make_section``)."""
    return {
        "doc_id": doc_id_for_url(source_url),
        "source_type": source_type,
        "source_url": (source_url or "").strip(),
        "title": (title or "").strip() or "(không tiêu đề)",
        "published_date": published_date or "",
        "category": category or "",
        "platform": platform or "",
        "social_group": social_group or "",
        "meta": meta or {},
        "sections": sections,
    }


def make_manifest_entry(
    row: dict[str, str],
    *,
    source_url: str,
    title: str,
    published_date: str,
    category: str,
    interim_file: str,
    payload: dict[str, Any] | None = None,
    is_ocr: bool = False,
) -> dict[str, Any]:
    """Tạo 1 dòng ``manifest_interim.jsonl`` từ row manifest raw + payload doc."""
    sections = (payload or {}).get("sections", [])
    n_chars = sum(len(s.get("text") or "") for s in sections)
    return {
        "doc_id": doc_id_for_url(source_url),
        "raw_file": row.get("file_name", ""),
        "raw_kind": row.get("source_kind", ""),
        "source_type": RAW_KIND_TO_SOURCE_TYPE.get(row.get("source_kind", ""), "web"),
        "source_url": source_url,
        "title": title,
        "published_date": published_date or "",
        "category": category or "",
        "platform": row.get("platform", "") or "",
        "social_group": row.get("social_group", "") or "",
        "interim_file": interim_file,
        "is_ocr": bool(is_ocr),
        "n_sections": len(sections),
        "n_chars": n_chars,
    }


# --------------------------------------------------------------------------- manifest fragments


def write_manifest_fragment(kind: str, entries: Iterable[dict[str, Any]], interim_dir: Path | None = None) -> Path:
    """Ghi fragment ``data/interim/_manifest_<kind>.jsonl`` (được phép ghi đè khi chạy lại)."""
    interim_dir = Path(interim_dir or INTERIM_DIR)
    interim_dir.mkdir(parents=True, exist_ok=True)
    name = MANIFEST_FRAGMENTS.get(kind, f"_manifest_{kind}.jsonl")
    p = interim_dir / name
    entries = list(entries)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return p


def read_manifest_fragment(kind: str, interim_dir: Path | None = None) -> list[dict[str, Any]]:
    interim_dir = Path(interim_dir or INTERIM_DIR)
    name = MANIFEST_FRAGMENTS.get(kind, f"_manifest_{kind}.jsonl")
    p = interim_dir / name
    out: list[dict[str, Any]] = []
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def merge_manifest_fragments(interim_dir: Path | None = None) -> tuple[Path, int]:
    """Gộp mọi fragment hiện có → ``data/interim/manifest_interim.jsonl`` (sort ổn định, unique doc_id)."""
    interim_dir = Path(interim_dir or INTERIM_DIR)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for kind in ("pdf", "web", "social", "facebook"):
        for e in read_manifest_fragment(kind, interim_dir):
            key = e.get("doc_id") or e.get("source_url") or ""
            if key in seen:
                logger.warning("manifest_interim: trùng doc_id %s (%s) → bỏ bản sau", key, e.get("raw_file"))
                continue
            seen.add(key)
            merged.append(e)
    merged.sort(key=lambda e: (e.get("raw_kind", ""), e.get("raw_file", ""), e.get("doc_id", "")))
    out = interim_dir / "manifest_interim.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for e in merged:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return out, len(merged)


# --------------------------------------------------------------------------- text sanity


def count_nfd(text: str) -> int:
    """Số ký tự mà ``unicodedata.normalize('NFC', text) != text`` (0 = đã chuẩn NFC)."""
    return 0 if to_nfc(text) == text else 1


def ensure_clean_text(text: str) -> str:
    """Chuẩn hoá lần cuối trước khi ghi interim (NFC + whitespace)."""
    return normalize_text(text or "")


__all__ = [
    "RAW_KIND_TO_SOURCE_TYPE",
    "load_raw_manifest",
    "iter_rows",
    "is_social_web_row",
    "interim_path",
    "write_interim_doc",
    "_nfc_fields",
    "make_doc",
    "make_manifest_entry",
    "write_manifest_fragment",
    "read_manifest_fragment",
    "merge_manifest_fragments",
    "count_nfd",
    "ensure_clean_text",
]
