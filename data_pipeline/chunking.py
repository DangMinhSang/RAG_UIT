"""Chunking helpers: offline interim→chunks pipeline and local/mock JSONL utilities.

Bước 3 – Chunking & gắn metadata: ``data/interim/`` → ``data/processed/chunks.jsonl``.

Quy chuẩn: ``agents(MQ).md`` §4 Bước 3.

Nguyên tắc chính
================
* Mỗi dòng output là 1 JSON khớp 100% ``shared.schema.Chunk`` (validate bằng Pydantic).
* ``chunk_id`` = ``sha1(f"{source_url}|{chunk_index}")[:24]`` – ổn định qua các lần chạy
  (incremental update ở Bước 4 dựa vào id này). ``chunk_index`` đánh theo từng **section**
  (doc logic riêng) – với tài liệu 1 section thì đúng bằng số thứ tự chunk trong tài liệu.
* **Context Injection (bắt buộc)** – tiền tố đầu mỗi ``text``::

      [Văn bản: {title} | {so_quyet_dinh} | {published_date}] {chương/điều}
      {nội_dung}

  (với Facebook / social: ``[Bài đăng: {page} | {date}] {title}`` / ``[Video: ...]``...).
* **Bảng Markdown không bao giờ bị cắt ngang**: 1 bảng (gồm header + separator + tất cả
  dòng ``|``) là 1 đơn vị nguyên vẹn; bảng lớn hơn ngưỡng vẫn giữ trọn trong 1 chunk.
* **Quy chế / Quy định** (PDF hoặc web có ``Chương``/``Điều``): tách theo
  ``Chương [IVXLCDM\\d]+`` và ``Điều \\d+\\.``; trong 1 Điều tách theo ``Khoản``
  (``^\\d+\\.\\s``); gom các khoản đến ~300–600 token (ước lượng ``normalize.estimate_tokens``);
  Điều quá dài thì tách nhỏ theo khoản/đoạn với **overlap** 1 khoản hoặc ~50–80 token.
* **Văn bản thường** (web, PDF không có cấu trúc Điều, social document): tách theo đoạn
  ``\\n\\n`` / heading, gom đến ~300–600 token, overlap ~50–80 token; không cắt câu/bảng.
* **Facebook** (và post/video ngắn): ≤ 500 token → 1 bài = 1 chunk; > 500 token → tách theo
  ``\\n\\n``, mỗi chunk giữ tiêu đề/dòng đầu + ngày đăng + tên page ở đầu.
* **YouTube transcript**: cắt theo đoạn/câu đến ~300–600 token, mỗi chunk có prefix
  ``[Video: {title} | {date}]`` (giữ ngữ cảnh video).
* Output sắp xếp ổn định theo ``(source_type, source_url, chunk_index)``; ghi file atomic.

Chạy: ``python -m data_pipeline.chunking [--limit-docs N] [--debug]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from shared import config
from shared.config import CHUNKS_PATH, INTERIM_DIR, PROCESSED_DIR
from shared.schema import Chunk, is_valid_iso_date, resolve_chunk_status
from data_pipeline.parsers import normalize as nz

logger = logging.getLogger("data_pipeline.chunking")

# --------------------------------------------------------------------------- config values
MIN_TOKENS = config.get_chunk_min_tokens()      # 300
MAX_TOKENS = config.get_chunk_max_tokens()      # 600
OVERLAP_TOKENS = config.get_chunk_overlap_tokens()  # 64
FB_MAX_TOKENS = config.get_fb_chunk_max_tokens()    # 500

#: số ký tự tương ứng 1 token (dùng khi cần cắt theo ký tự trong đoạn quá dài)
CHARS_PER_TOKEN = 3.0

# --------------------------------------------------------------------------- local/mock JSONL API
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

    primary_status = record.get("status")
    status = resolve_chunk_status(
        "active" if primary_status is None else primary_status,
        metadata.get("status"),
        location=f"Record {index}",
    )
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
    """Preserve record order and retain the most restrictive valid status."""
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
    status = resolve_chunk_status(chunk.status, chunk.metadata.get("status"), location="Chunk")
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

# --------------------------------------------------------------------------- offline pipeline
# --------------------------------------------------------------------------- regex cấu trúc
#: mốc Chương/Điều – chấp nhận cả dạng markdown ``## **Điều 1. ...**`` / ``**Điều 4** _. ...``
_CHUONG_RE = re.compile(
    r"(?m)^[ \t]{0,3}(?:#{1,6}[ \t]*)?\*{0,2}[ \t]{0,2}(?:CHƯƠNG|Chương)[ \t]+([IVXLCDM]+|\d+)[ \t*_.:]*[ \t]*(.*)$"
)
_DIEU_RE = re.compile(
    r"(?m)^[ \t]{0,3}(?:#{1,6}[ \t]*)?\*{0,2}[ \t]{0,2}(?:Điều|ĐIỀU)[ \t]+(\d+[a-zA-Z]?)[ \t*_.:]*[ \t]*(.*)$"
)
#: dòng mục lục chỉ có nhãn "Điều 12." / "Chương 3." không kèm nội dung
_BARE_DIEU_RE = re.compile(r"^[ \t#*_.:]*(?:Điều|ĐIỀU)[ \t]+\d+[a-zA-Z]?[ \t*_.:]*$")
_BARE_CHUONG_RE = re.compile(r"^[ \t#*_.:]*(?:CHƯƠNG|Chương)[ \t]+(?:[IVXLCDM]+|\d+)[ \t*_.:]*$")
_DOT_LEADER_RE = re.compile(r"[.…]{6,}")
#: chừa chỗ cho dòng Context Injection (prefix) khi gom body vào ngưỡng MAX_TOKENS
PREFIX_RESERVE_TOKENS = 70
_KHOAN_RE = re.compile(r"(?m)^[ \t]{0,4}(\d{1,3})\s*[.)][ \t]+(?=\S)")
#: dòng đánh số mục kiểu "1. ..." (dùng cho văn bản không có Điều)
_NUM_HEAD_RE = re.compile(r"(?m)^[ \t]{0,3}(\d{1,2})[.)][ \t]+(?=[A-ZÀ-ỸĐ])")
_TABLE_LINE_RE = re.compile(r"^\s*\|")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+")
_URL_RE = re.compile(r"https?://\S+")
#: dòng mục lục kiểu "Điều 1. Phạm vi ....... 4" (dot leader + số trang) → bỏ khi tách Điều
_TOC_LINE_RE = re.compile(r"\.{5,}\s*\d+\s*$|…{2,}\s*\d+\s*$|\s{3,}\d{1,3}\s*$")
_TRANG_RE = re.compile(r"(?m)^[ \t]*Trang\s+\d+\s*/\s*\d+[ \t]*$")
_PAGE_NUM_RE = re.compile(r"(?m)^[ \t]*[-–—]?\s*\d{1,3}\s*[-–—]?[ \t]*$")


# =========================================================================== helpers


def _tokens(text: str) -> int:
    return nz.estimate_tokens(text)


def _hash_chunk(source_url: str, chunk_index: int) -> str:
    return hashlib.sha1(f"{source_url}|{chunk_index}".encode("utf-8")).hexdigest()[:24]


def _is_table_start(lines: list[str], i: int) -> bool:
    """True nếu dòng i mở đầu 1 bảng markdown (header + separator ``|---|``)."""
    if i + 1 >= len(lines):
        return False
    if not lines[i].lstrip().startswith("|"):
        return False
    nxt = lines[i + 1].strip()
    if _TABLE_SEP_RE.match(nxt) and "-" in nxt:
        return True
    # bảng không có separator (một số OCR/pipe thô) → coi là bảng nếu ≥2 dòng liên tiếp bắt đầu bằng |
    return i + 2 < len(lines) and lines[i + 2].lstrip().startswith("|")


def _take_table(lines: list[str], i: int) -> tuple[str, int]:
    """Lấy trọn 1 bảng bắt đầu ở dòng i → (text_bảng, next_index)."""
    j = i
    n = len(lines)
    # header + separator + các dòng |
    while j < n and lines[j].lstrip().startswith("|"):
        j += 1
    # bỏ dòng trống ngay sau bảng (không thuộc bảng)
    block = "\n".join(lines[i:j])
    return block, j


def split_blocks_preserve_tables(text: str) -> list[dict]:
    """Tách văn bản thành các **đơn vị nguyên tử** không thể cắt ngang:

    * ``{"kind": "table", "text": "| ... |\\n|---|\\n..."}`` – 1 bảng markdown trọn vẹn
      (gồm header, separator, mọi dòng dữ liệu – kể cả khi có dòng trống xen giữa vẫn gộp);
    * ``{"kind": "para", "text": "..."}`` – đoạn văn thường (tách theo ``\\n\\n`` hoặc
      dòng heading đứng riêng);
    * ``{"kind": "heading", "text": "..."}`` – dòng heading markdown (``#...``).
    """
    lines = (text or "").replace("\r\n", "\n").split("\n")
    out: list[dict] = []
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if buf:
            t = "\n".join(buf).strip("\n")
            if t.strip():
                out.append({"kind": "para", "text": t.strip()})
            buf = []

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if _is_table_start(lines, i):
            flush()
            # gom các dòng bảng liền nhau
            j = i
            while j < n and (lines[j].lstrip().startswith("|") or (not lines[j].strip() and j + 1 < n and lines[j + 1].lstrip().startswith("|"))):
                j += 1
            while j > i and not lines[j - 1].strip():
                j -= 1
            block = "\n".join(lines[i:j]).strip()
            out.append({"kind": "table", "text": block})
            i = j
            continue
        if _HEADING_RE.match(ln):
            flush()
            out.append({"kind": "heading", "text": ln.strip()})
            i += 1
            continue
        if not ln.strip():
            # ranh giới đoạn
            if buf:
                flush()
            i += 1
            continue
        buf.append(ln)
        i += 1
    flush()
    return out


def _safe_cut(text: str, max_chars: int, *, overlap_chars: int = 0) -> list[str]:
    """Cắt 1 đoạn quá dài thành các phần ≤ *max_chars* tại ranh giới câu/từ (ưu tiên câu).

    Trả về list các phần (mỗi phần là substring liên tục của *text*); phần sau overlap phần
    trước ~*overlap_chars* ký tự (snap về đầu câu/từ gần nhất).
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    # tách câu (giữ dấu câu) – tiếng Việt: . ! ? … theo sau là khoảng trắng + chữ hoa/số
    sents = re.split(r"(?<=[.!?…])\s+(?=[A-ZÀ-ỸĐ0-9\"'“(\[])", text)
    # nếu câu quá dài → tách theo dòng, rồi theo từ
    pieces: list[str] = []
    for s in sents:
        if len(s) <= max_chars:
            pieces.append(s)
        else:
            for part in _split_long_sentence(s, max_chars):
                pieces.append(part)
    parts: list[str] = []
    cur = ""
    for p in pieces:
        cand = (cur + " " + p).strip() if cur else p
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                parts.append(cur)
                cur = _overlap_tail(cur, overlap_chars) + " " + p if overlap_chars > 0 else p
            else:
                cur = p
            if len(cur) > max_chars:
                # cắt bớt phần overlap nếu vượt
                cur = cur[-max_chars:]
    if cur.strip():
        parts.append(cur.strip())
    return parts


def _split_long_sentence(s: str, max_chars: int) -> list[str]:
    """Câu quá dài → cắt theo dòng, rồi theo từ."""
    if len(s) <= max_chars:
        return [s]
    out: list[str] = []
    words = s.split(" ")
    cur = ""
    for w in words:
        cand = (cur + " " + w) if cur else w
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                out.append(cur)
            # 1 từ quá dài → cắt cứng
            while len(w) > max_chars:
                out.append(w[:max_chars])
                w = w[max_chars:]
            cur = w
    if cur:
        out.append(cur)
    return out


def _split_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Cắt *text* theo câu/từ sao cho mỗi phần có ``_tokens(phần) <= max_tokens``.

    Dùng khi ước lượng token (dựa trên số từ + dấu câu) cao hơn ngưỡng ký tự – ví dụ
    transcript nói nhiều dấu câu, OCR nhiều ký tự đặc biệt – để không có chunk vượt trần.
    """
    text = (text or "").strip()
    if not text:
        return []
    if _tokens(text) <= max_tokens:
        return [text]
    sents = re.split(r"(?<=[.!?…])\s+", text)
    out: list[str] = []
    cur = ""
    for s in sents:
        if _tokens(s) > max_tokens:
            if cur:
                out.append(cur)
                cur = ""
            wcur = ""
            for w in s.split(" "):
                cand = (wcur + " " + w) if wcur else w
                if _tokens(cand) <= max_tokens:
                    wcur = cand
                else:
                    if wcur:
                        out.append(wcur)
                    # từ đơn quá dài → cắt cứng theo ký tự
                    while w and _tokens(w) > max_tokens and len(w) > 1:
                        k = max(1, int(len(w) * max_tokens / max(1, _tokens(w)) * 0.8))
                        out.append(w[:k])
                        w = w[k:]
                    wcur = w
            if wcur:
                out.append(wcur)
            continue
        cand = (cur + " " + s).strip() if cur else s
        if _tokens(cand) <= max_tokens:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = s
    if cur:
        out.append(cur)
    return out


def _pack_text_by_tokens(paras: list[str], *, prefix: str, max_tokens: int, joiner: str = "\n\n") -> list[str]:
    """Gom các đoạn *paras* thành các block sao cho ``prefix + joiner + block`` ≤ max_tokens."""
    reserve = (_tokens(prefix) + 2) if prefix else 0
    budget = max(40, max_tokens - reserve)
    out: list[str] = []
    cur = ""
    for p in paras:
        p = p.strip()
        if not p:
            continue
        if _tokens(p) > budget:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_split_by_tokens(p, budget))
            continue
        cand = (cur + joiner + p) if cur else p
        if _tokens(cand) <= budget:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


def _has_md_table(text: str) -> bool:
    """True nếu *text* chứa ít nhất 1 bảng markdown thực sự (dòng ``|---|``)."""
    return any(_TABLE_SEP_RE.match(l.strip()) and "-" in l for l in (text or "").split("\n"))


def _split_text_table_safe(text: str, max_tokens: int) -> list[str]:
    """Cắt *text* > max_tokens theo câu/từ nhưng KHÔNG cắt giữa chừng một dòng bảng markdown.

    Bảng nhiều dòng (bắt đầu & kết thúc bằng ``|``) được coi là nguyên tử: nếu cả bảng
    ≤ max_tokens thì nó nằm trọn trong 1 phần; nếu bản thân bảng > max_tokens vẫn giữ
    trọn bảng thành 1 phần riêng (theo quy chuẩn "không cắt ngang bảng").
    """
    text = (text or "").strip()
    if not text:
        return []
    if _tokens(text) <= max_tokens:
        return [text]
    # tách theo dòng; gom dòng bắt đầu bằng "|" liên tiếp thành 1 khối bảng
    lines = text.split("\n")
    blocks: list[tuple[str, str]] = []  # (kind, text) kind: pipe | line
    buf: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].lstrip().startswith("|"):
            if buf:
                blocks.append(("line", "\n".join(buf)))
                buf = []
            j = i
            while j < n and lines[j].lstrip().startswith("|"):
                j += 1
            blocks.append(("pipe", "\n".join(lines[i:j])))
            i = j
        else:
            buf.append(lines[i])
            i += 1
    if buf:
        blocks.append(("line", "\n".join(buf)))

    out: list[str] = []
    cur = ""
    for kind, b in blocks:
        bt = _tokens(b)
        if kind == "pipe" and bt > max_tokens:
            # bảng quá lớn: giữ trọn (1 phần riêng)
            if cur.strip():
                out.append(cur)
                cur = ""
            out.append(b)
            continue
        if bt > max_tokens:
            # khối văn bản dài: cắt theo câu/từ
            if cur.strip():
                out.append(cur)
                cur = ""
            out.extend(_split_by_tokens(b, max_tokens))
            continue
        cand = (cur + "\n" + b) if cur else b
        if _tokens(cand) <= max_tokens:
            cur = cand
        else:
            if cur.strip():
                out.append(cur)
            cur = b
    if cur.strip():
        out.append(cur)
    return out


def _split_oversized_unit(u: "Unit", max_tokens: int) -> list["Unit"]:
    """Unit văn bản > max_tokens → cắt thành nhiều Unit cùng metadata (giữ nguyên bảng/heading)."""
    if u.kind in ("table", "heading") or u.tokens <= max_tokens:
        return [u]
    parts = _split_text_table_safe(u.text, max_tokens)
    return [
        Unit(text=p, kind="para", chuong=u.chuong, dieu=u.dieu, khoan=u.khoan, heading=u.heading)
        for p in parts
        if p.strip()
    ]


def _overlap_tail(text: str, overlap_chars: int) -> str:
    """Lấy phần đuôi ~overlap_chars ký tự, snap về ranh giới từ/câu."""
    if overlap_chars <= 0:
        return ""
    tail = text[-overlap_chars:]
    # snap về đầu câu nếu có trong tail
    m = re.search(r"[.!?…]\s+", tail)
    if m and m.end() < len(tail) - 10:
        return tail[m.end():].strip()
    # snap về ranh giới từ
    sp = tail.find(" ")
    if 0 <= sp < len(tail) // 2:
        tail = tail[sp + 1:]
    return tail.strip()


# =========================================================================== atom packing


@dataclass
class Unit:
    """1 đơn vị nội dung nguyên tử (bảng/đoạn/khoản) kèm metadata cấu trúc."""

    text: str
    kind: str = "para"  # para | table | heading | clause
    tokens: int = 0
    chuong: str = ""
    dieu: str = ""
    khoan: str = ""
    heading: str = ""

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = _tokens(self.text)


def pack_units(units: list[Unit], *, max_tokens: int = MAX_TOKENS, min_tokens: int = MIN_TOKENS, overlap_tokens: int = OVERLAP_TOKENS) -> list[list[Unit]]:
    """Gom các Unit thành các chunk ≤ *max_tokens* (ước lượng), giữ bảng nguyên vẹn.

    * Bảng có ``tokens > max_tokens`` vẫn nằm trọn 1 chunk riêng (không bao giờ cắt bảng).
    * Không ghép bảng vào giữa đoạn văn: bảng vào chunk riêng hoặc ghép với đoạn ngắn liền kề
      nếu tổng ≤ max_tokens.
    * Overlap: khi mở chunk mới, lấy lại phần đuôi (đoạn/khoản cuối) của chunk trước nếu
      overlap_tokens > 0 và tổng vẫn ≤ max_tokens – thực hiện ở mức **khoản/đoạn** (không
      nhân bản bảng).
    """
    chunks: list[list[Unit]] = []
    cur: list[Unit] = []
    cur_tok = 0

    # unit văn bản quá trần (đoạn dài chưa kịp cắt, OCR nhiều dấu câu…) → cắt nhỏ trước khi gom
    expanded: list[Unit] = []
    for u in units:
        if u.kind not in ("table", "heading") and u.tokens > max_tokens:
            expanded.extend(_split_oversized_unit(u, max_tokens))
        else:
            expanded.append(u)
    units = expanded

    def _flush() -> None:
        nonlocal cur, cur_tok
        if cur:
            chunks.append(cur)
        cur = []
        cur_tok = 0

    def _overlap_units(prev: list[Unit]) -> list[Unit]:
        """Lấy các unit cuối của chunk trước (bỏ bảng, heading, khoản quá lớn) tổng ~overlap_tokens."""
        if overlap_tokens <= 0:
            return []
        picked: list[Unit] = []
        tot = 0
        for u in reversed(prev):
            if u.kind in ("table", "heading"):
                break
            if u.tokens > overlap_tokens:
                break
            if tot + u.tokens > overlap_tokens:
                break
            picked.insert(0, u)
            tot += u.tokens
        return picked

    for u in units:
        if u.kind == "heading":
            # heading luôn đi cùng nội dung phía sau; nếu chunk đã đầy thì flush trước
            if cur and cur_tok + u.tokens > max_tokens:
                _flush()
            cur.append(u)
            cur_tok += u.tokens
            continue

        if u.kind == "table":
            # bảng to → chunk riêng (không bao giờ cắt bảng)
            if u.tokens > max_tokens:
                _flush()
                chunks.append([u])
                continue
            if cur and cur_tok + u.tokens > max_tokens:
                _flush()
            cur.append(u)
            cur_tok += u.tokens
            continue

        # unit văn bản (đã được cắt ≤ max_tokens ở trên)
        if cur and cur_tok + u.tokens > max_tokens:
            prev = cur
            _flush()
            cur = _overlap_units(prev)
            cur_tok = sum(x.tokens for x in cur)
            if cur and cur_tok + u.tokens > max_tokens:
                # phần overlap không còn chỗ → bỏ overlap thay vì vượt trần
                cur, cur_tok = [], 0
        cur.append(u)
        cur_tok += u.tokens

    _flush()
    return chunks


# =========================================================================== text utilities for chunk body


def _clean_for_chunk(text: str) -> str:
    """Làm sạch nhẹ text chunk: NFC, bỏ trang ``Trang X/Y``, dòng chỉ có số trang."""
    t = nz.to_nfc(text or "")
    t = _TRANG_RE.sub("", t)
    # bỏ dòng chỉ chứa số trang đơn lẻ (khi nằm giữa các dòng trống)
    lines = t.split("\n")
    out = []
    for i, ln in enumerate(lines):
        if re.fullmatch(r"[ \t]*\d{1,3}[ \t]*", ln):
            prev_blank = (i == 0) or (not lines[i - 1].strip())
            next_blank = (i == len(lines) - 1) or (not lines[i + 1].strip())
            if prev_blank or next_blank:
                continue
        out.append(ln)
    t = "\n".join(out)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _context_prefix(
    *,
    title: str,
    so_quyet_dinh: str,
    published_date: str,
    chuong: str = "",
    dieu: str = "",
    khoan: str = "",
    kind: str = "document",
    author: str = "",
) -> str:
    """Dựng dòng Context Injection theo đúng mẫu AGENTS.md.

    Quy chế: ``[Văn bản: {title} | {so_quyet_dinh} | {published_date}] {chương/điều}``
    Facebook: ``[Bài đăng: {author} | {published_date}] {title}``
    Video/transcript: ``[Video: {title} | {published_date}]``
    Question/khác: ``[Văn bản: ...] {title}``
    """
    t = nz.collapse_ws(title or "").replace("|", "/")[:200].strip()
    if not t:
        t = "(không tiêu đề)"
    sqd = (so_quyet_dinh or "").strip()
    date = (published_date or "").strip()
    if kind == "post":
        who = nz.collapse_ws(author or "Facebook UIT")
        return f"[Bài đăng: {who} | {date}] {t}".strip() if date else f"[Bài đăng: {who}] {t}".strip()
    if kind in ("video", "video_transcript", "video_description"):
        # ngày đăng không có trong nguồn (nhiều transcript) → bỏ hẳn phần ngày, không để "| ]"
        return f"[Video: {t} | {date}]".strip() if date else f"[Video: {t}]".strip()
    loc = " ".join(x for x in (chuong, dieu, khoan) if x)
    # giữ đúng mẫu [Văn bản: title | so_quyet_dinh | published_date]; bỏ phần rỗng cho gọn
    parts = [t]
    if sqd:
        parts.append(sqd)
    if date:
        parts.append(date)
    if kind == "regulation":
        head = f"[Văn bản: {' | '.join(parts)}]"
    else:
        head = f"[Văn bản: {' | '.join(parts)}]"
    return f"{head} {loc}".strip() if loc else head


# =========================================================================== regulation chunking


def _extract_structure_units(text: str) -> tuple[list[Unit], dict[str, int]]:
    """Tách văn bản quy chế thành các Unit theo ``Chương`` → ``Điều`` → ``Khoản``.

    Trả về ``(units, stats)``; mỗi Unit mang ``chuong``, ``dieu``, ``khoan`` hiện hành.
    Các dòng mục lục (dot leader + số trang) và tiêu đề vô nghĩa bị bỏ.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    # 1) bỏ dòng mục lục + trang + nhãn "Điều N."/"Chương X" trơ trọi (mục lục)
    clean_lines: list[str] = []
    for ln in lines:
        s = ln.strip()
        plain = s.strip("|").strip()  # dòng mục lục có thể bị bọc trong ô bảng "|Điều 1. ...|"
        if _TOC_LINE_RE.search(s) or _TOC_LINE_RE.search(plain):
            continue
        if _TRANG_RE.match(ln):
            continue
        # dòng toàn dấu chấm dẫn (kể cả khi dính "<br>" hoặc số trang cuối "|... 4|")
        if _DOT_LEADER_RE.search(plain):
            continue
        if _BARE_DIEU_RE.match(plain) or _BARE_CHUONG_RE.match(plain):
            continue
        clean_lines.append(ln)
    text = "\n".join(clean_lines)

    # ngân sách body của 1 unit (trừ chỗ cho prefix Context Injection + mốc Điều/Khoản)
    body_max = max(MIN_TOKENS, MAX_TOKENS - PREFIX_RESERVE_TOKENS - 20)

    # 2) tìm mốc Chương/Điều trên dòng đầu (dùng vị trí ký tự)
    marks: list[tuple[int, str, str, str]] = []  # (pos, type, id, label)
    for m in _CHUONG_RE.finditer(text):
        # bỏ Chương nằm trong dòng bảng / quá ngắn (vd "Chương 1." 1 mình là heading thật vẫn giữ)
        chuong_id = m.group(1)
        chuong_title = (m.group(2) or "").strip()
        marks.append((m.start(), "chuong", chuong_id, f"Chương {chuong_id}"))
    for m in _DIEU_RE.finditer(text):
        dieu_id = m.group(1)
        marks.append((m.start(), "dieu", dieu_id, f"Điều {dieu_id}"))
    marks.sort(key=lambda x: x[0])
    # loại Chương/Điều trùng vị trí / nằm ngay sau (heading Chương rồi Điều)
    n_dieu = sum(1 for x in marks if x[1] == "dieu")
    n_chuong = sum(1 for x in marks if x[1] == "chuong")
    stats = {"dieu_marks": n_dieu, "chuong_marks": n_chuong}

    if n_dieu < 2 and n_chuong < 1:
        return [], stats

    # 3) cắt văn bản theo mốc: mỗi Điều = 1 khối, Chương = nhãn
    #    (phần trước Điều/Chương đầu tiên → "preamble")
    units: list[Unit] = []
    cur_chuong = ""
    cur_chuong_title = ""
    cur_dieu = ""
    segs: list[tuple[str, str, str, str, str]] = []  # (type, id, chuong, dieu, raw)

    if marks and marks[0][0] > 0:
        preamble = text[: marks[0][0]].strip()
        if preamble:
            segs.append(("preamble", "", "", "", preamble))

    for idx, (pos, typ, mid, label) in enumerate(marks):
        end = marks[idx + 1][0] if idx + 1 < len(marks) else len(text)
        raw = text[pos:end].strip()
        if typ == "chuong":
            cur_chuong = label
            # tiêu đề chương: dòng ngay sau "Chương X" nếu không phải Điều
            nxt = text[end:end + 200].split("\n", 1)[0].strip() if end < len(text) else ""
            cur_chuong_title = nxt[:120]
            segs.append(("chuong", mid, cur_chuong, "", raw))
        else:
            segs.append(("dieu", mid, cur_chuong, f"Điều {mid}", raw))

    # 4) mỗi điều → tách khoản theo ``^\d+\.\s`` (hoặc ``^\d+\)``)
    #    Điều ngắn (< max_tokens) giữ nguyên 1 unit; Điều dài → tách khoản rồi gom.
    floating_chuong = ""   # Chương đang mở (khi gặp văn bản không có Điều)
    pending_chuong_heading: tuple[str, str] | None = None

    for typ, mid, chuong, dieu, raw in segs:
        if typ == "chuong":
            # heading Chương: nối với tiêu đề (nếu có)
            head_line, _, rest = raw.partition("\n")
            title_line = rest.split("\n", 1)[0].strip() if rest else ""
            if title_line and len(title_line) < 160 and not _DIEU_RE.match(title_line):
                body = rest.split("\n", 1)[1] if "\n" in rest else ""
                chuong_text = f"{head_line.strip()}\n{title_line}".strip()
            else:
                chuong_text = head_line.strip()
                body = rest
            floating_chuong = chuong
            if body.strip():
                # nội dung ngay dưới heading Chương (trước Điều đầu) → unit riêng
                units.append(Unit(text=body.strip(), kind="para", chuong=chuong))
            units.append(Unit(text=chuong_text, kind="heading", chuong=chuong, heading=chuong))
            continue

        if typ == "preamble":
            # phần mở đầu (số hiệu, căn cứ...) – giữ 1 unit, không gắn Điều
            txt = _clean_for_chunk(raw)
            if txt:
                units.append(Unit(text=txt, kind="para", chuong=""))
            continue

        # typ == "dieu"
        dieu_text = _clean_for_chunk(raw)
        if not dieu_text:
            continue
        # tách phần tiêu đề Điều (dòng đầu) với nội dung
        first_nl = dieu_text.find("\n")
        dieu_head = dieu_text if first_nl < 0 else dieu_text[:first_nl].strip()
        dieu_body = "" if first_nl < 0 else dieu_text[first_nl + 1:].strip()
        if _tokens(dieu_text) <= MAX_TOKENS:
            units.append(Unit(text=dieu_text, kind="para", chuong=chuong or floating_chuong, dieu=dieu, heading=dieu_head))
            continue
        # Điều dài: tách theo khoản
        clauses = _split_khoan(dieu_body)
        # gom các khoản nhỏ lại; khoản đơn lẻ quá lớn → cắt theo câu (giữ overlap sau)
        cur_txt = dieu_head
        cur_tok = _tokens(dieu_head)
        cur_khoan = ""
        first_emitted = False
        prev_clause: tuple[str, int] | None = None
        for k_head, k_body, k_txt in clauses:
            kt = _tokens(k_txt)
            if cur_tok + kt <= MAX_TOKENS and (not first_emitted or cur_tok < MIN_TOKENS):
                cur_txt = cur_txt + "\n\n" + k_txt if cur_txt else k_txt
                cur_tok += kt
                cur_khoan = cur_khoan or k_head
                continue
            # emit current
            if cur_txt.strip():
                units.append(
                    Unit(
                        text=cur_txt.strip(),
                        kind="para",
                        chuong=chuong or floating_chuong,
                        dieu=dieu,
                        khoan=cur_khoan,
                        heading=dieu_head,
                    )
                )
                first_emitted = True
            if kt > MAX_TOKENS:
                # khoản quá lớn → tách câu (overlap ~50–80 token giữa các phần)
                for part in _split_text_table_safe(k_txt, body_max):
                # (cắt theo token thực, giữ nguyên khối bảng; không dùng _safe_cut để khỏi cắt ngang dòng "|")
                    units.append(
                        Unit(text=part, kind="para", chuong=chuong or floating_chuong, dieu=dieu, khoan=k_head, heading=dieu_head)
                    )
                cur_txt, cur_tok, cur_khoan = "", 0, ""
            else:
                # overlap 1 khoản: mở chunk mới bằng lại khoản trước nếu nó đủ nhỏ (≤ OVERLAP_TOKENS)
                cur_txt, cur_tok, cur_khoan = k_txt, kt, k_head
                if prev_clause and prev_clause[1] + kt <= MAX_TOKENS and prev_clause[1] <= OVERLAP_TOKENS:
                    cur_txt = prev_clause[0] + "\n\n" + k_txt
                    cur_tok = prev_clause[1] + kt
                first_emitted = True
            prev_clause = (k_txt, kt)
        if cur_txt.strip():
            units.append(
                Unit(text=cur_txt.strip(), kind="para", chuong=chuong or floating_chuong, dieu=dieu, khoan=cur_khoan, heading=dieu_head)
            )

    return units, stats


def _split_khoan(dieu_body: str) -> list[tuple[str, str, str]]:
    """Tách thân 1 Điều thành các khoản ``[(khoan_id, raw, text), ...]``.

    Khoản bắt đầu bằng ``^\\d+\\.\\s`` hoặc ``^\\d+\\)``; phần trước khoản 1 (nếu có) là khoản ``""``.
    """
    if not dieu_body.strip():
        return []
    ms = list(_KHOAN_RE.finditer(dieu_body))
    out: list[tuple[str, str, str]] = []
    if not ms:
        return [("", dieu_body.strip(), dieu_body.strip())]
    pre = dieu_body[: ms[0].start()].strip()
    if pre:
        out.append(("", pre, pre))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(dieu_body)
        raw = dieu_body[m.start():end].strip()
        out.append((m.group(1), raw, raw))
    return out


# =========================================================================== general (web/social) chunking


def _general_units(text: str) -> list[Unit]:
    """Chia văn bản thường thành Unit (bảng nguyên vẹn; đoạn quá dài → cắt theo câu)."""
    blocks = split_blocks_preserve_tables(text)
    units: list[Unit] = []
    max_chars = int(MAX_TOKENS * CHARS_PER_TOKEN)
    for b in blocks:
        t = _clean_for_chunk(b["text"])
        if not t:
            continue
        if b["kind"] == "table":
            units.append(Unit(text=t, kind="table"))
            continue
        if b["kind"] == "heading":
            if _tokens(t) > MAX_TOKENS:
                # heading dính cả đoạn văn dài (markdown bị dồn dòng) → cắt như đoạn văn
                for part in _cut_long_para(t, max_chars):
                    units.append(Unit(text=part, kind="para"))
            else:
                units.append(Unit(text=t, kind="heading", heading=t.lstrip("# ").strip()))
            continue
        # para: nếu quá max → cắt nhỏ theo câu (không bảng)
        if _tokens(t) > MAX_TOKENS:
            # tách thêm theo dòng đánh số mục (1. ..., 2. ...) để giữ cấu trúc list
            for part in _cut_long_para(t, max_chars):
                # nếu vẫn vượt ngưỡng token (nhiều dấu câu) → cắt nhỏ hơn theo câu
                if _tokens(part) > MAX_TOKENS:
                    step = max(400, int(len(part) * MAX_TOKENS / max(1, _tokens(part)) * 0.95))
                    for sub in _safe_cut(part, step, overlap_chars=int(OVERLAP_TOKENS * CHARS_PER_TOKEN)):
                        if _tokens(sub) > MAX_TOKENS * 1.25 and len(sub) > 400:
                            sub_step = max(300, int(len(sub) * MAX_TOKENS / max(1, _tokens(sub)) * 0.9))
                            for sub2 in _safe_cut(sub, sub_step):
                                units.append(Unit(text=sub2, kind="para"))
                        else:
                            units.append(Unit(text=sub, kind="para"))
                else:
                    units.append(Unit(text=part, kind="para"))
        else:
            units.append(Unit(text=t, kind="para"))
    return units


def _cut_long_para(t: str, max_chars: int) -> list[str]:
    """Đoạn quá dài: ưu tiên cắt theo dòng trống/dòng đánh số, rồi theo câu."""
    # nếu có nhiều dòng đánh số mục "1. " → tách tại đó
    sub = re.split(r"(?m)(?=^\s*\d{1,2}[.)]\s+)", t)
    sub = [s.strip() for s in sub if s.strip()]
    parts: list[str] = []
    for s in sub:
        if len(s) <= max_chars:
            parts.append(s)
        else:
            parts.extend(_safe_cut(s, max_chars))
    # gom lại nếu các parts nhỏ (không vượt max_chars)
    out: list[str] = []
    cur = ""
    for p in parts:
        cand = (cur + "\n" + p).strip() if cur else p
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


# =========================================================================== facebook / social post chunking


def _split_long_text_blocks(text: str, max_chars: int) -> list[str]:
    """Tách text > ngưỡng theo ``\\n\\n`` (đoạn), gom đến max_chars; đoạn quá dài → theo câu."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    blocks: list[str] = []
    cur = ""
    for p in paras:
        if len(p) > max_chars:
            if cur:
                blocks.append(cur)
                cur = ""
            blocks.extend(_safe_cut(p, max_chars))
            continue
        cand = (cur + "\n\n" + p) if cur else p
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                blocks.append(cur)
            cur = p
    if cur:
        blocks.append(cur)
    return blocks


def chunk_post(
    text: str,
    *,
    title: str,
    date: str,
    author: str,
    max_tokens: int = FB_MAX_TOKENS,
    prefix: str | None = None,
) -> list[str]:
    """Chunk 1 bài đăng (Facebook/Instagram/Threads/TikTok): ≤ max → 1 chunk; > max → tách
    theo ``\\n\\n``, mỗi phần có lại dòng tiêu đề/đầu + ngày + tên Page."""
    t = _clean_for_chunk(text)
    if not t:
        return []
    if _tokens(t) <= max_tokens:
        return [t]
    head = (title or t.split("\n", 1)[0]).strip()[:120]
    who = nz.collapse_ws(author or "Facebook UIT")
    prefix = prefix or f"[Bài đăng: {who} | {date}] {head}".strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    blocks = _pack_text_by_tokens(paras, prefix=prefix, max_tokens=max_tokens)
    out: list[str] = []
    for b in blocks:
        if b.strip():
            out.append(f"{prefix}\n{b.strip()}".strip())
    return out


# =========================================================================== transcript chunking


def chunk_transcript(text: str, *, title: str, date: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Chunk transcript YouTube: prefix ``[Video: {title} | {date}]``; cắt theo câu/đoạn.

    Ngân sách token tính **cả prefix** để ``_tokens(chunk) <= max_tokens``.
    """
    t = _clean_for_chunk(text)
    if not t:
        return []
    prefix = _context_prefix(title=title, so_quyet_dinh="", published_date=date, kind="video_transcript")
    if _tokens(t) + _tokens(prefix) + 2 <= max_tokens:
        return [f"{prefix}\n{t}"]
    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    blocks = _pack_text_by_tokens(paras, prefix=prefix, max_tokens=max_tokens)
    return [f"{prefix}\n{c}".strip() for c in blocks if c.strip()]


# =========================================================================== document → sections → chunks


@dataclass
class ChunkOut:
    text: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _is_regulation_doc(category: str, text: str) -> bool:
    """Quyết định dùng chunker cấu trúc Điều/Khoản: có ≥2 mốc ``Điều N.`` hoặc ≥1 Chương."""
    n_dieu = len(_DIEU_RE.findall(text))
    n_chuong = len(_CHUONG_RE.findall(text))
    return n_dieu >= 2 or n_chuong >= 1


def _drop_pure_headings(units: list[Unit]) -> list[Unit]:
    """Bỏ unit heading thuần (``Chương X``); giữ heading+tiêu đề chương nếu có nội dung chữ."""
    out: list[Unit] = []
    for u in units:
        if u.kind == "heading":
            t = u.text.strip()
            # chỉ giữ nếu có dòng tiêu đề thật (dài, không chỉ "Chương I")
            if len(t.split("\n")) >= 2 and len(t) > 25:
                out.append(u)
            continue
        out.append(u)
    return out


def _build_regulation_chunks(doc: dict, sec: dict) -> list[ChunkOut]:
    text = sec.get("text") or ""
    title = sec.get("title") or doc.get("title") or ""
    date = sec.get("date") or doc.get("published_date") or ""
    url = sec.get("url") or doc.get("source_url") or ""
    category = doc.get("category") or ""
    sqd = nz.extract_so_quyet_dinh(title, text)
    units, stats = _extract_structure_units(text)
    if not units:
        return []
    # bỏ heading thuần (chỉ "Chương X" không kèm nội dung) – nội dung được gắn nhãn qua prefix
    units = [u for u in _drop_pure_headings(units) if u.text.strip()]
    # ngân sách body = MAX_TOKENS trừ chỗ cho dòng Context Injection (prefix) để tổng ≤ MAX_TOKENS
    base_prefix = _context_prefix(title=title, so_quyet_dinh=sqd, published_date=date, kind="regulation")
    reserve = min(PREFIX_RESERVE_TOKENS * 2, _tokens(base_prefix) + 20)
    body_budget = max(MIN_TOKENS, MAX_TOKENS - reserve)
    packed = pack_units(units, max_tokens=body_budget, min_tokens=MIN_TOKENS, overlap_tokens=OVERLAP_TOKENS)
    out: list[ChunkOut] = []
    for ci, cu in enumerate(packed):
        # xác định chương/điều/khoản chính của chunk (lấy mốc đầu tiên có)
        chuong = next((u.chuong for u in cu if u.chuong), "")
        dieu = next((u.dieu for u in cu if u.dieu), "")
        khoan = next((u.khoan for u in cu if u.khoan), "")
        # nhãn "chương/điều" sau prefix: ưu tiên "Chương X – Điều Y" hoặc "Điều Y"
        loc_parts = []
        if chuong:
            loc_parts.append(chuong)
        if dieu:
            loc_parts.append(dieu)
        loc = " – ".join(loc_parts)
        body = "\n\n".join(u.text for u in cu if u.text.strip())
        # bảng có thể nằm trong unit "para" của khối Điều/Khoản (OCR) → nhận diện theo nội dung
        has_table = any(u.kind == "table" for u in cu) or _has_md_table(body)
        # bỏ heading thuần nếu chunk chỉ có mỗi heading → skip khi rỗng nội dung
        prefix = _context_prefix(title=title, so_quyet_dinh=sqd, published_date=date, kind="regulation")
        if loc:
            prefix += f" {loc}"
        if khoan:
            prefix += f" | Khoản {khoan}"
        full = f"{prefix}\n{body}".strip()
        meta = {
            "doc_id": doc.get("doc_id") or "",
            "chunk_index": ci,
            "so_quyet_dinh": sqd,
            "chuong": chuong,
            "dieu": dieu,
            "khoan": khoan,
            "has_table": bool(has_table),
            "token_count": _tokens(full),
            "section_kind": sec.get("kind") or "document",
        }
        out.append(ChunkOut(text=full, chunk_index=ci, metadata=meta))
    return out


def _build_general_chunks(doc: dict, sec: dict, *, kind: str = "document") -> list[ChunkOut]:
    text = sec.get("text") or ""
    title = sec.get("title") or doc.get("title") or ""
    date = sec.get("date") or doc.get("published_date") or ""
    sqd = nz.extract_so_quyet_dinh(title, text)
    units = _general_units(text)
    if not units:
        return []
    base_prefix = _context_prefix(
        title=title,
        so_quyet_dinh=sqd,
        published_date=date,
        kind=("regulation" if kind == "regulation" else "document"),
    )
    reserve = min(PREFIX_RESERVE_TOKENS * 2, _tokens(base_prefix) + 20)
    body_budget = max(MIN_TOKENS, MAX_TOKENS - reserve)
    packed = pack_units(units, max_tokens=body_budget, min_tokens=MIN_TOKENS, overlap_tokens=OVERLAP_TOKENS)
    out: list[ChunkOut] = []
    for ci, cu in enumerate(packed):
        body = "\n\n".join(u.text for u in cu if u.text.strip())
        if not body.strip():
            continue
        has_table = any(u.kind == "table" for u in cu) or _has_md_table(body)
        heading = next((u.heading for u in cu if u.kind == "heading" and u.heading), "")
        prefix = _context_prefix(
            title=title,
            so_quyet_dinh=sqd,
            published_date=date,
            kind=("regulation" if kind == "regulation" else "document"),
        )
        if heading and kind != "regulation":
            prefix += f" | {nz.collapse_ws(heading)[:120]}"
        full = f"{prefix}\n{body}".strip()
        meta = {
            "doc_id": doc.get("doc_id") or "",
            "chunk_index": ci,
            "so_quyet_dinh": sqd,
            "chuong": "",
            "dieu": "",
            "khoan": "",
            "has_table": bool(has_table),
            "token_count": _tokens(full),
            "section_kind": sec.get("kind") or "document",
        }
        out.append(ChunkOut(text=full, chunk_index=ci, metadata=meta))
    return out


def _build_social_post_chunks(doc: dict, sec: dict) -> list[ChunkOut]:
    """Bài đăng Face/IG/Threads/TikTok: 1 bài = 1 chunk (≤500 tok) hoặc tách theo đoạn."""
    text = sec.get("text") or ""
    title = sec.get("title") or doc.get("title") or ""
    date = sec.get("date") or doc.get("published_date") or ""
    author = sec.get("author") or doc.get("meta", {}).get("author") or _author_from_doc(doc)
    pieces = chunk_post(text, title=title, date=date, author=author, max_tokens=FB_MAX_TOKENS)
    out: list[ChunkOut] = []
    skind = sec.get("kind") or "post"
    for ci, p in enumerate(pieces):
        # piece đầu tiên đã có prefix "[Bài đăng: ...]" nếu bài > ngưỡng; nếu ngắn thì thêm prefix
        if not p.startswith("[Bài đăng:") and not p.startswith("[Video:"):
            p = f"{_context_prefix(title=title, so_quyet_dinh='', published_date=date, kind='post', author=author)}\n{p}".strip()
        meta = {
            "doc_id": doc.get("doc_id") or "",
            "chunk_index": ci,
            "author": author,
            "so_quyet_dinh": "",
            "chuong": "",
            "dieu": "",
            "khoan": "",
            "has_table": any(l.lstrip().startswith("|") for l in p.split("\n")),
            "token_count": _tokens(p),
            "section_kind": skind,
        }
        for k in ("post_id", "video_id", "platform"):
            v = (sec.get("meta") or {}).get(k) or (doc.get("meta") or {}).get(k)
            if v:
                meta[k] = v
        if not meta.get("platform"):
            meta["platform"] = doc.get("platform") or ""
        out.append(ChunkOut(text=p, chunk_index=ci, metadata=meta))
    return out


def _build_video_chunks(doc: dict, sec: dict) -> list[ChunkOut]:
    """YouTube transcript/description; TikTok video → prefix ``[Video: title | date]``."""
    skind = sec.get("kind") or "video"
    text = sec.get("text") or ""
    title = sec.get("title") or doc.get("title") or ""
    date = sec.get("date") or doc.get("published_date") or ""
    author = sec.get("author") or ""
    if skind == "video_transcript":
        pieces = chunk_transcript(text, title=title, date=date, max_tokens=MAX_TOKENS)
    elif skind == "video_description":
        prefix = _context_prefix(title=title, so_quyet_dinh="", published_date=date, kind="video_description")
        t = _clean_for_chunk(text)
        if _tokens(t) + _tokens(prefix) + 2 <= MAX_TOKENS:
            pieces = [f"{prefix}\n{t}"] if t else []
        else:
            # ngân sách token tính cả prefix; mỗi phần giữ lại dòng tiêu đề video
            paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
            pieces = [f"{prefix}\n{p}" for p in _pack_text_by_tokens(paras, prefix=prefix, max_tokens=MAX_TOKENS)]
    else:  # video TikTok (caption)
        author = author or "TikTok UIT"
        prefix = _context_prefix(title=title, so_quyet_dinh="", published_date=date, kind="video")
        pieces = chunk_post(text, title=title, date=date, author=author, max_tokens=FB_MAX_TOKENS, prefix=prefix)
        fixed = []
        for p in pieces:
            if not p.startswith("[Video:"):
                p = f"{prefix}\n{p}".strip()
            fixed.append(p)
        pieces = fixed
    out: list[ChunkOut] = []
    for ci, p in enumerate(pieces):
        if not p.strip():
            continue
        meta = {
            "doc_id": doc.get("doc_id") or "",
            "chunk_index": ci,
            "author": author,
            "so_quyet_dinh": "",
            "chuong": "",
            "dieu": "",
            "khoan": "",
            "has_table": False,
            "token_count": _tokens(p),
            "section_kind": skind,
        }
        for k in ("video_id", "post_id", "platform"):
            v = (sec.get("meta") or {}).get(k) or (doc.get("meta") or {}).get(k)
            if v:
                meta[k] = v
        if not meta.get("platform"):
            meta["platform"] = doc.get("platform") or ""
        out.append(ChunkOut(text=p, chunk_index=ci, metadata=meta))
    return out


def _author_from_doc(doc: dict) -> str:
    m = doc.get("meta") or {}
    for k in ("author", "page", "channel"):
        if m.get(k):
            return str(m[k])
    return "Facebook UIT"


# =========================================================================== doc-level driver

_ISO_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_YEAR_RE = re.compile(r"\A[0-9]+\Z")
_MIN_YEAR = 1900
_MAX_YEAR = 2099


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _lifecycle_status(doc: Mapping[str, Any], sec: Mapping[str, Any]) -> str:
    """Merge optional ``status`` fields conservatively across doc and section."""
    resolved = "active"
    for location, source, nested in (
        ("section", sec, _mapping_or_empty(sec.get("meta"))),
        ("document", doc, _mapping_or_empty(doc.get("meta"))),
    ):
        primary = source.get("status")
        nested_status = nested.get("status")
        if primary is None and nested_status is None:
            continue
        status = resolve_chunk_status(
            "active" if primary is None else primary,
            nested_status,
            location=location,
        )
        resolved = resolve_chunk_status(resolved, status)
    return resolved


def _explicit_effective_year(doc: Mapping[str, Any], sec: Mapping[str, Any]) -> int | None:
    """Validate an explicit ``effective_year`` (section first, then document)."""
    value: Any = None
    location = "document"
    for location, source in (
        ("section.meta", _mapping_or_empty(sec.get("meta"))),
        ("section", sec),
        ("document.meta", _mapping_or_empty(doc.get("meta"))),
        ("document", doc),
    ):
        candidate = source.get("effective_year")
        if candidate is not None:
            value = candidate
            break
    if value is None:
        return None
    year = None
    if isinstance(value, int) and not isinstance(value, bool):
        year = value
    elif isinstance(value, str) and _YEAR_RE.match(value.strip()):
        digits = value.strip().lstrip("0")
        if len(digits) == 4:
            year = int(digits)
    if year is None or not _MIN_YEAR <= year <= _MAX_YEAR:
        raise ValueError(
            f"{location}: effective_year must be an integer year 1900-2099; "
            f"received type {type(value).__name__}"
        )
    return year


def _year_from_iso_date(value: Any) -> int | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _ISO_DATE_RE.match(text) or not is_valid_iso_date(text):
        return None
    year = int(text[:4])
    return year if _MIN_YEAR <= year <= _MAX_YEAR else None


def _lifecycle_effective_year(doc: Mapping[str, Any], sec: Mapping[str, Any], date: str) -> int | None:
    """Explicit year wins; otherwise derive it from the document/section date at ingestion."""
    explicit = _explicit_effective_year(doc, sec)
    if explicit is not None:
        return explicit
    return _year_from_iso_date(date)


def _chunk_section(doc: dict, sec: dict) -> list[ChunkOut]:
    """Chọn chiến lược chunking cho 1 section theo loại tài liệu."""
    skind = sec.get("kind") or "document"
    text = sec.get("text") or ""
    source_type = doc.get("source_type") or "web"
    category = doc.get("category") or ""
    if skind == "post":
        # Facebook JSON posts + IG/Threads/Facebook-md posts
        return _build_social_post_chunks(doc, sec)
    if skind in ("video", "video_transcript", "video_description"):
        return _build_video_chunks(doc, sec)
    # document: PDF/web/social document
    if source_type == "pdf" or _is_regulation_doc(category, text):
        if _is_regulation_doc(category, text):
            chunks = _build_regulation_chunks(doc, sec)
            if chunks:
                return chunks
        return _build_general_chunks(doc, sec, kind=("regulation" if "Quy chế" in category else "document"))
    # web / social document
    if "Quy chế" in category and _is_regulation_doc(category, text):
        chunks = _build_regulation_chunks(doc, sec)
        if chunks:
            return chunks
    return _build_general_chunks(doc, sec, kind="document")


#: section kind → source_type ép (vì social dùng source_type="web" theo schema)
_SECTION_KIND_TO_SOURCE_TYPE = {
    "post": None,  # do doc.raw_kind quyết định
}


def iter_interim_docs(interim_dir: Path, limit: int | None = None) -> Iterable[dict]:
    """Đọc ``manifest_interim.jsonl`` + file interim tương ứng (theo thứ tự ổn định)."""
    man = interim_dir / "manifest_interim.jsonl"
    if not man.exists():
        raise FileNotFoundError(f"Thiếu {man}. Chạy trước: python -m data_pipeline.parsers.run_all")
    entries = []
    with man.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    entries.sort(key=lambda e: (e.get("raw_kind", ""), e.get("interim_file", ""), e.get("doc_id", "")))
    if limit:
        entries = entries[:limit]
    for e in entries:
        p = interim_dir / e["interim_file"]
        if not p.exists():
            logger.warning("thiếu file interim %s (bỏ qua)", e["interim_file"])
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("JSON interim lỗi %s: %s (bỏ qua)", e["interim_file"], exc)
            continue
        payload.setdefault("raw_kind", e.get("raw_kind", ""))
        payload.setdefault("source_type", e.get("source_type", "web"))
        payload.setdefault("source_url", e.get("source_url", ""))
        payload.setdefault("title", e.get("title", ""))
        payload.setdefault("published_date", e.get("published_date", ""))
        payload.setdefault("category", e.get("category", ""))
        payload.setdefault("platform", e.get("platform", ""))
        payload.setdefault("social_group", e.get("social_group", ""))
        yield payload


def build_chunks(interim_dir: Path | None = None, *, limit_docs: int | None = None) -> tuple[list[Chunk], dict[str, Any]]:
    """Sinh toàn bộ ``Chunk`` từ interim. Trả về ``(chunks, stats)``."""
    interim_dir = Path(interim_dir or INTERIM_DIR)
    stats: dict[str, Any] = {
        "docs_total": 0,
        "docs_chunked": 0,
        "docs_empty": 0,
        "sections_total": 0,
        "chunks": 0,
        "by_source_type": Counter(),
        "by_section_kind": Counter(),
        "by_strategy": Counter(),
        "skipped_short": 0,
        "max_token_seen": 0,
        "errors": [],
    }
    chunks: list[Chunk] = []
    # để chunk_index đánh liên tục trong 1 "tài liệu logic" (section) ta dùng bộ đếm riêng:
    # key = (source_url, section_id) → index. Với doc 1 section: index = vị trí chunk.
    # Chunk_id = sha1(source_url|chunk_index) – nhưng nhiều section có thể cùng source_url gốc
    # (social file) → dùng url của section (đã tách theo bài), nếu trùng nữa mới thêm section_id.
    used_ids: set[str] = set()

    for doc in iter_interim_docs(interim_dir, limit_docs):
        stats["docs_total"] += 1
        sections = doc.get("sections") or []
        if not sections:
            stats["docs_empty"] += 1
            continue
        doc_chunks: list[Chunk] = []
        doc_source_type = doc.get("source_type") or "web"
        if doc_source_type not in ("pdf", "web", "facebook"):
            doc_source_type = "web"
        try:
            for sec in sections:
                stats["sections_total"] += 1
                sec_url = (sec.get("url") or doc.get("source_url") or "").strip()
                if not sec_url.startswith(("http://", "https://")):
                    logger.warning("section không có URL hợp lệ (doc %s) → bỏ", doc.get("doc_id"))
                    continue
                # source_type theo bảng chuẩn: social → web; facebook post → facebook
                sec_kind = sec.get("kind") or "document"
                stype = doc_source_type
                if doc.get("raw_kind") == "facebook":
                    stype = "facebook"
                # clone doc với url/title/date của section để builder dùng đúng
                sec_doc = dict(doc)
                sec_doc["source_url"] = sec_url
                sec_doc["source_type"] = stype
                outs = _chunk_section(sec_doc, sec)
                if not outs:
                    continue
                sec_title = (sec.get("title") or doc.get("title") or "(không tiêu đề)").strip()
                sec_date = (sec.get("date") or doc.get("published_date") or "").strip()
                sec_date = nz.to_iso_date(sec_date) if sec_date else ""
                chunk_status = _lifecycle_status(doc, sec)
                effective_year = _lifecycle_effective_year(doc, sec, sec_date)
                for co in outs:
                    cidx = co.chunk_index
                    cid = _hash_chunk(sec_url, cidx)
                    if cid in used_ids:
                        # hiếm: trùng (vd 2 section cùng url) → thêm section_id vào hash
                        cid = hashlib.sha1(f"{sec_url}|{sec.get('section_id', '')}|{cidx}".encode("utf-8")).hexdigest()[:24]
                        k = 1
                        while cid in used_ids:
                            cid = hashlib.sha1(f"{sec_url}|{sec.get('section_id', '')}|{cidx}|{k}".encode("utf-8")).hexdigest()[:24]
                            k += 1
                    used_ids.add(cid)
                    meta = dict(co.metadata)
                    meta["chunk_index"] = cidx
                    if doc.get("raw_kind"):
                        meta["raw_kind"] = doc.get("raw_kind")
                    if doc.get("platform"):
                        meta.setdefault("platform", doc.get("platform"))
                    if doc.get("social_group"):
                        meta.setdefault("social_group", doc.get("social_group"))
                    if sec.get("author"):
                        meta.setdefault("author", sec.get("author"))
                    if doc.get("meta", {}).get("raw_file"):
                        meta.setdefault("source_file", doc["meta"]["raw_file"])
                    # content hash (ổn định theo nội dung, để phát hiện thay đổi nếu cần)
                    meta["content_hash"] = hashlib.sha1(co.text.encode("utf-8")).hexdigest()[:16]
                    meta["status"] = chunk_status
                    if effective_year is not None:
                        meta["effective_year"] = effective_year
                    try:
                        chunk = Chunk(
                            chunk_id=cid,
                            text=co.text,
                            status=chunk_status,
                            source_type=stype,  # type: ignore[arg-type]
                            source_url=sec_url,
                            title=sec_title or "(không tiêu đề)",
                            published_date=sec_date,
                            category=(doc.get("category") or "").strip(),
                            metadata=meta,
                        )
                    except Exception as exc:  # noqa: BLE001
                        stats["errors"].append({"doc": doc.get("doc_id"), "error": f"{type(exc).__name__}: {exc}"})
                        logger.error("Chunk không hợp lệ (doc %s, section %s): %s", doc.get("doc_id"), sec.get("section_id"), exc)
                        continue
                    doc_chunks.append(chunk)
                    tc = int(meta.get("token_count") or 0)
                    stats["max_token_seen"] = max(stats["max_token_seen"], tc)
                    stats["by_source_type"][stype] += 1
                    stats["by_section_kind"][sec_kind] += 1
                    if sec_kind in ("post", "video", "video_description", "video_transcript"):
                        stats["by_strategy"]["post/video"] += 1
                    elif meta.get("dieu") or meta.get("chuong"):
                        stats["by_strategy"]["regulation"] += 1
                    else:
                        stats["by_strategy"]["general"] += 1
        except Exception as exc:  # noqa: BLE001
            stats["errors"].append({"doc": doc.get("doc_id"), "error": f"{type(exc).__name__}: {exc}"})
            logger.exception("Lỗi chunk doc %s: %s", doc.get("doc_id"), exc)
            continue
        if doc_chunks:
            stats["docs_chunked"] += 1
            chunks.extend(doc_chunks)
        else:
            stats["docs_empty"] += 1

    # sắp xếp ổn định: (source_type, source_url, chunk_index, chunk_id)
    def _sort_key(c: Chunk):
        return (c.source_type, c.source_url, int(c.metadata.get("chunk_index", 0) or 0), c.chunk_id)

    chunks.sort(key=_sort_key)
    stats["chunks"] = len(chunks)
    return chunks, stats


def write_chunks(chunks: list[Chunk], path: Path | None = None) -> Path:
    path = Path(path or CHUNKS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def describe_stats(stats: dict[str, Any]) -> dict[str, Any]:
    out = dict(stats)
    out["by_source_type"] = dict(stats["by_source_type"])
    out["by_section_kind"] = dict(stats["by_section_kind"])
    out["by_strategy"] = dict(stats["by_strategy"])
    return out


def run(interim_dir: Path | None = None, out_path: Path | None = None, *, limit_docs: int | None = None) -> dict[str, Any]:
    t0 = time.time()
    chunks, stats = build_chunks(interim_dir, limit_docs=limit_docs)
    p = write_chunks(chunks, out_path)
    out: dict[str, Any] = {"output": str(p), "elapsed_seconds": round(time.time() - t0, 1)}
    out.update(describe_stats(stats))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chunking interim → data/processed/chunks.jsonl")
    ap.add_argument("--limit-docs", type=int, default=None, help="chỉ xử lý N doc đầu (test)")
    ap.add_argument("--debug", action="store_true", help="in thống kê chi tiết + mẫu")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, config.get_log_level(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    stats = run(limit_docs=args.limit_docs)
    printable = {k: v for k, v in stats.items() if k != "errors"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    if stats.get("errors"):
        print(f"errors ({len(stats['errors'])}):")
        for e in stats["errors"][:20]:
            print("  -", e.get("doc"), "|", e.get("error", "")[:200])
    if args.debug:
        from collections import Counter as _C

        toks = []
        path = Path(stats["output"])
        for line in path.open("r", encoding="utf-8"):
            o = json.loads(line)
            toks.append(int(o["metadata"].get("token_count") or 0))
        toks.sort()
        n = len(toks)
        if n:
            qs = [toks[int(n * q)] for q in (0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)]
            print("token quantiles [p5,p25,p50,p75,p90,p95,p99]:", qs, "max", toks[-1])
            buckets = _C()
            for t in toks:
                if t < 100:
                    buckets["<100"] += 1
                elif t < 300:
                    buckets["100-299"] += 1
                elif t <= 600:
                    buckets["300-600"] += 1
                elif t <= 800:
                    buckets["601-800"] += 1
                else:
                    buckets[">800"] += 1
            print("token buckets:", dict(buckets))
    return 0 if not stats.get("errors") else 1


if __name__ == "__main__":
    raise SystemExit(main())
