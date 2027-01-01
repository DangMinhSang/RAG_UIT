"""Bước 2 – Parse Social: ``data/raw/social/**/*.md`` (YouTube, TikTok, Instagram, Threads,
Facebook-md, LinkedIn, khác) → interim (nhiều section / file, mỗi bài/video là 1 section).

Hợp đồng: ``data_pipeline/INTERIM_CONTRACT.md`` (mục *social*).

Nhóm file theo cột ``social_group`` trong ``data/raw/manifest.csv``:

* ``youtube_transcript``  → 1 section ``kind="video_transcript"`` / video (2261 video).
* ``youtube_description`` → 1 section ``kind="video_description"`` / video (322 video).
* ``tiktok``              → 02a/02b/02c: 1 section ``kind="video"`` / video (619 video của
  ``@tuyensinhuit``); 05: 1 section ``kind="video"`` / video của ``@tuoi.tre.uit`` (table +
  block chi tiết); 03/04/01/06/02 (chi tiết/index/phân tích/hồ sơ) → ``document``.
* ``instagram_posts_md``  → 1 section ``kind="post"`` / bài (24 bài, 2 tài khoản).
* ``threads_posts_md``    → 1 section ``kind="post"`` / bài (53 bài, 2 tài khoản).
* ``facebook_posts_md``   → không đưa bài trùng ``posts.jsonl`` vào nữa (đã parse ở
  ``parse_facebook``); chỉ giữ **các bài chưa có trong posts.jsonl** (nếu có) + bảng tổng hợp.
  Nếu tất cả bài đều đã có trong posts.jsonl → log ``skip`` và không tạo doc.
* ``youtube_comments``    → bỏ (nhiễu: bình luận không phải admin + phụ lục mã điểm danh).
* ``index`` / ``notes``   → bỏ (chỉ mục/ghi chú kỹ thuật thu thập, không phải nội dung RAG).
* ``other``               → 1 section ``kind="document"`` / mục ``##`` (hồ sơ kênh, trang tĩnh,
  danh sách kênh...). Mục ghi chú kỹ thuật/giới hạn bị bỏ qua. Riêng file diễn đàn
  (mọi ``##`` là ``Chủ đề #<id> — ...``): **mỗi chủ đề = 1 section riêng** (không gộp mục ngắn),
  ``url``/``date`` lấy từ dòng ``**Nguồn:**`` / ``**Ngày:**`` của chính chủ đề.

Ngày đăng: lấy từ chính khối (``**Ngày đăng:**``), bảng ``02_youtube_..._danh_sach_video.md``
và bảng ``05``; với transcript của kênh chính (``@uitchannel``) ưu tiên map ngày từ metadata
đã thu thập ở ``SOURCE_DATA_DIR/08_mang_xa_hoi/_raw/youtube`` (``meta/*.jsonl`` +
``comments/*.info.json``, chỉ đọc) nếu thư mục tồn tại. Không có ngày → ``""``.

Chạy: ``python -m data_pipeline.parsers.parse_social``
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from shared import config
from shared.config import INTERIM_DIR, RAW_DIR, SOURCE_DATA_DIR
from data_pipeline.parsers import interim_io as iio
from data_pipeline.parsers import normalize as nz

logger = logging.getLogger("data_pipeline.parsers.parse_social")

MIN_SECTION_CHARS = 12
MIN_TRANSCRIPT_CHARS = 5  # transcript cực ngắn (vài từ) vẫn giữ
MIN_DOC_CHARS = 40

#: nhóm bị bỏ hẳn (không có nội dung RAG)
SKIP_GROUPS = {"youtube_comments", "index", "notes"}

#: nội dung mục con (## / ###) bị coi là ghi chú kỹ thuật → bỏ khi tách document
_TECH_HEADING_RE = re.compile(
    r"(giới hạn|ghi chú kỹ thuật|phương pháp|hạn chế truy cập|những gì truy cập|"
    r"các url đã thử|giới hạn truy cập|đã thử|kiểm tra các kênh không liên quan)",
    re.I,
)

_YOUTUBE_ID_RE = re.compile(r"\*\*Video ID:?\*\*\s*:?\s*`([A-Za-z0-9_-]{6,20})`")
_TRANSCRIPT_MARKER_RE = re.compile(r"\*\*(Transcript[^*\n]*?)\*\*\s*:?\s*\n")
_DESC_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]*)?(?:\*\*)?[ \t]*Mô tả[^\n]{0,80}?[ \t]*:[ \t]*(?:\*\*)?[ \t]*(?:\n|$)")
_TITLE_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]*)?(?:\*\*)?[ \t]*(?:Nội dung|Caption)[^\n]{0,80}?[ \t]*:[ \t]*(?:\*\*)?[ \t]*(?:\n|$)")


# =========================================================================== helpers


def _split_blocks(body: str, level: int = 3) -> list[tuple[str, str]]:
    """Tách markdown theo heading cấp *level* → list ``(heading, content)`` (bỏ phần trước heading đầu)."""
    pat = re.compile(r"(?m)^" + "#" * level + r" ([^\n]+)\n")
    ms = list(pat.finditer(body))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        out.append((m.group(1).strip(), body[m.end():end]))
    return out


def _strip_quote(text: str) -> str:
    """Bỏ ký hiệu trích dẫn ``> `` đầu dòng (giữ nội dung)."""
    lines = []
    for ln in (text or "").split("\n"):
        lines.append(re.sub(r"^\s{0,3}>\s?", "", ln))
    return "\n".join(lines)


def _field(text: str, name: str) -> str:
    """Lấy giá trị của dòng ``- **Name:** value`` (hoặc ``- **Name**: value``)."""
    m = re.search(r"(?m)^[-*]\s*\*\*" + re.escape(name) + r"\s*:?\*\*\s*:?\s*(.+)$", text)
    if m:
        return m.group(1).strip()
    m = re.search(r"\*\*" + re.escape(name) + r"\s*:?\*\*\s*:?\s*([^\n·]+)", text)
    return m.group(1).strip() if m else ""


def _first_url(text: str, prefer: tuple[str, ...] = ()) -> str:
    urls = re.findall(r"https?://[^\s)\]<>\"']+", text)
    for pat in prefer:
        for u in urls:
            if pat in u:
                return u.rstrip(".,;")
    return urls[0].rstrip(".,;") if urls else ""


def _clean_title(text: str) -> str:
    """Bỏ emoji/markdown/thumbnail còn sót trong tiêu đề (giữ chữ)."""
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text or "")  # [text](url) → text
    t = t.replace("`", "").replace("**", "")
    t = re.sub(r"^\s*(?:#+\s*)", "", t)
    return nz.collapse_ws(t).strip()


def _first_line(text: str, max_len: int = 120) -> str:
    for ln in (text or "").split("\n"):
        s = _clean_title(ln)
        if s:
            return s[:max_len].strip()
    return ""


def _parse_table_row(line: str) -> list[str]:
    """Tách 1 dòng bảng markdown (tôn trọng ``\\|`` đã escape)."""
    parts = re.split(r"(?<!\\)\|", line.strip())
    cells = [p.strip().replace("\\|", "|") for p in parts[1:-1]]
    return cells


def _rows_from_tables(md: str) -> list[list[str]]:
    """Trả về các dòng dữ liệu (bỏ header + separator) của mọi bảng markdown."""
    lines = md.split("\n")
    rows: list[list[str]] = []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].lstrip().startswith("|") and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            # header at i, separator at i+1
            i += 2
            while i < n and lines[i].lstrip().startswith("|"):
                cells = _parse_table_row(lines[i])
                if cells:
                    rows.append(cells)
                i += 1
        else:
            i += 1
    return rows


def _section_text(raw: str, *, clean_fb: bool = False) -> str:
    t = nz.clean_facebook_text(raw) if clean_fb else nz.normalize_text(raw)
    return t


# =========================================================================== date maps


def _build_youtube_date_map(raw_dir: Path, source_data_dir: Path | None) -> dict[str, str]:
    """Map ``video_id → YYYY-MM-DD`` từ:
    1. metadata đã thu thập ở ``SOURCE_DATA_DIR/08_mang_xa_hoi/_raw/youtube`` (meta/*.jsonl,
       comments/*.info.json) – chỉ đọc, tuỳ chọn;
    2. bảng ``02_youtube_uitchannel_danh_sach_video.md`` (cột Ngày đăng);
    3. khối ``03a``/``03b`` (``**Ngày đăng:** dd/mm/yyyy``);
    4. bảng ``05_youtube_uittv_podcast_an_ninh_mang.md``.
    """
    dates: dict[str, str] = {}

    def _add(vid: str, val: Any) -> None:
        vid = (vid or "").strip()
        if not vid or vid in dates:
            return
        iso = nz.to_iso_date(val)
        if iso:
            dates[vid] = iso

    src_yt = (Path(source_data_dir) / "08_mang_xa_hoi" / "_raw" / "youtube") if source_data_dir else None
    if src_yt and src_yt.is_dir():
        for f in sorted((src_yt / "meta").glob("*.jsonl")) if (src_yt / "meta").is_dir() else []:
            try:
                for line in f.open("r", encoding="utf-8"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        o = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    _add(o.get("id") or o.get("video_id") or "", o.get("upload_date"))
            except OSError as exc:
                logger.warning("không đọc được %s: %s", f, exc)
        cdir = src_yt / "comments"
        if cdir.is_dir():
            for f in sorted(cdir.glob("*.info.json")):
                try:
                    o = json.loads(f.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                _add(o.get("id") or f.name.split(".")[0], o.get("upload_date"))

    yt_dir = raw_dir / "social" / "youtube"

    # 02 – danh sách video (nhiều bảng, cột Ngày đăng dd/mm/yyyy)
    p02 = yt_dir / "02_youtube_uitchannel_danh_sach_video.md"
    if p02.exists():
        txt = p02.read_text(encoding="utf-8")
        for m in re.finditer(
            r"(?m)^\|\s*\d+\s*\|\s*`([A-Za-z0-9_-]{6,20})`\s*\|[^|\n]*\|[^|\n]*\|\s*(\d{1,2}/\d{1,2}/\d{4})\s*\|",
            txt,
        ):
            _add(m.group(1), m.group(2))
        for m in re.finditer(
            r"(?m)^\|\s*\d+\s*\|\s*`([A-Za-z0-9_-]{6,20})`\s*\|[^|\n]*\|\s*(\d{1,2}/\d{1,2}/\d{4})\s*\|",
            txt,
        ):
            _add(m.group(1), m.group(2))
        # bảng 8: Video ID | Tiêu đề | Ngày đăng | ...
        for m in re.finditer(
            r"(?m)^\|\s*`([A-Za-z0-9_-]{6,20})`\s*\|[^|\n]*\|\s*(\d{1,2}/\d{1,2}/\d{4})\s*\|", txt
        ):
            _add(m.group(1), m.group(2))

    # 03a / 03b – khối mô tả có Ngày đăng
    for f in sorted(yt_dir.glob("03*.md")):
        txt = f.read_text(encoding="utf-8")
        for head, body in _split_blocks(txt, 3):
            vid_m = _YOUTUBE_ID_RE.search(head) or _YOUTUBE_ID_RE.search(body[:400])
            d_m = re.search(r"\*\*Ngày đăng:\*\*\s*(\d{1,2}/\d{1,2}/\d{4})", body[:600])
            if vid_m and d_m:
                _add(vid_m.group(1), d_m.group(1))

    # 05 – bảng video @UITTV (Video ID ... ngày)
    p05 = yt_dir / "05_youtube_uittv_podcast_an_ninh_mang.md"
    if p05.exists():
        txt = p05.read_text(encoding="utf-8")
        for m in re.finditer(
            r"(?m)^\|\s*\d+\s*\|\s*`([A-Za-z0-9_-]{6,20})`[^\n]*?\|\s*(\d{1,2}/\d{1,2}/\d{4})\s*\|", txt
        ):
            _add(m.group(1), m.group(2))

    return dates


# =========================================================================== youtube transcript


def parse_youtube_transcripts(
    row: dict[str, str], body: str, date_map: dict[str, str], author_default: str
) -> list[dict]:
    """``### <title>`` blocks → mỗi block 1 section ``video_transcript``."""
    sections: list[dict] = []
    for idx, (head, content) in enumerate(_split_blocks(body, 3)):
        vid_m = _YOUTUBE_ID_RE.search(content[:500]) or _YOUTUBE_ID_RE.search(head)
        tm = _TRANSCRIPT_MARKER_RE.search(content)
        if not vid_m or not tm:
            continue
        vid = vid_m.group(1)
        transcript = content[tm.end():].strip()
        if not transcript:
            continue
        # bỏ các dòng ghi chú kỹ thuật rời sau transcript (nếu có)
        transcript = re.split(r"(?m)^\s*(?:\*\*)?(?:Ghi chú|Nguồn|Lưu ý)\b", transcript)[0].strip()
        title = _clean_title(head) or f"Transcript video {vid}"
        channel = _field(content[:900], "Kênh")
        url = f"https://www.youtube.com/watch?v={vid}"
        date = date_map.get(vid, "")
        meta = {"video_id": vid}
        for key, meta_key in (("Thời lượng", "duration"), ("Lượt xem", "views"), ("Ngôn ngữ phụ đề", "lang")):
            v = _field(content[:900], key)
            if v:
                meta[meta_key] = v[:80]
        if channel:
            meta["channel"] = channel
        sec = nz.make_section(
            transcript,
            section_id=f"{len(sections)}",
            kind="video_transcript",
            title=title,
            date=date,
            url=url,
            author=channel or author_default,
            meta=meta,
        )
        if len(sec["text"]) >= MIN_TRANSCRIPT_CHARS:
            sections.append(sec)
    return sections


# =========================================================================== youtube descriptions


def parse_youtube_descriptions(row: dict[str, str], body: str, author_default: str) -> list[dict]:
    sections: list[dict] = []
    for head, content in _split_blocks(body, 3):
        vid_m = _YOUTUBE_ID_RE.search(content[:500]) or _YOUTUBE_ID_RE.search(head)
        dm = _DESC_MARKER_RE.search(content)
        if not vid_m or not dm:
            continue
        vid = vid_m.group(1)
        desc = _strip_quote(content[dm.end():]).strip()
        # cắt phần sau nếu gặp heading kỹ thuật
        if not desc:
            continue
        title = _clean_title(head) or f"Video {vid}"
        d = _field(content[:600], "Ngày đăng")
        date = nz.to_iso_date(d.split("·")[0].strip()) if d else ""
        url = f"https://www.youtube.com/watch?v={vid}"
        platform = _field(content[:600], "Loại")
        playlist = _field(content[:600], "Playlist")
        meta = {"video_id": vid}
        if platform:
            meta["video_type"] = platform
        if playlist and playlist != "—":
            meta["playlist"] = playlist
        sec = nz.make_section(
            desc,
            section_id=f"{len(sections)}",
            kind="video_description",
            title=title,
            date=date,
            url=url,
            author=author_default,
            meta=meta,
        )
        if len(sec["text"]) >= MIN_SECTION_CHARS:
            sections.append(sec)
    return sections


# =========================================================================== tiktok


def _tiktok_author_from_url(url: str) -> str:
    m = re.search(r"tiktok\.com/@([A-Za-z0-9_.]+)", url or "")
    return m.group(1) if m else ""


def parse_tiktok_list_tables(row: dict[str, str], body: str) -> list[dict]:
    """02a/02b/02c: bảng ``| STT | Ngày đăng | Caption | Lượt xem | Thích | Chủ đề | Playlist | URL |``."""
    sections: list[dict] = []
    for cells in _rows_from_tables(body):
        if len(cells) < 8:
            continue
        stt, date_raw, caption, _views, _likes, topic, playlist, url = cells[:8]
        if not re.match(r"^\d+$", stt) or "tiktok.com" not in url:
            continue
        date = nz.to_iso_date(date_raw)
        cap = caption.strip()
        if cap in {"(không có caption)", "—", "-"} or len(cap) < 3:
            continue
        author = f"@{_tiktok_author_from_url(url)}" if _tiktok_author_from_url(url) else "TikTok UIT"
        text = nz.clean_facebook_text(cap)
        if len(text) < MIN_SECTION_CHARS:
            continue
        title = _first_line(text, 120) or f"Video TikTok {url.rsplit('/', 1)[-1]}"
        meta = {"platform": "tiktok"}
        if topic and topic != "—":
            meta["topic"] = topic
        if playlist and playlist != "—":
            meta["playlist"] = playlist
        sec = nz.make_section(
            text,
            section_id=f"{len(sections)}",
            kind="video",
            title=title,
            date=date,
            url=url,
            author=author,
            meta=meta,
        )
        sections.append(sec)
    return sections


def parse_tiktok_05(row: dict[str, str], body: str) -> list[dict]:
    """05 (@tuoi.tre.uit): bảng tổng hợp 31 video + khối chi tiết ``### N. `id` — dd/mm/yyyy``."""
    sections: list[dict] = []
    seen: set[str] = set()
    author = "Cán bộ Đoàn - Hội UIT (@tuoi.tre.uit)"
    # khối chi tiết (có caption nguyên văn) – ưu tiên
    for head, content in _split_blocks(body, 3):
        hm = re.match(r"^\d+\.\s*`?(\d{6,25})`?\s*[—–-]\s*(\d{1,2}/\d{1,2}/\d{4})\s*$", head.strip())
        if not hm:
            continue
        vid, d = hm.group(1), hm.group(2)
        tm = _TITLE_MARKER_RE.search(content)
        url = _first_url(content, ("tiktok.com",)) or f"https://www.tiktok.com/@tuoi.tre.uit/video/{vid}"
        if tm:
            cap = _strip_quote(content[tm.end():])
            # cắt khi sang heading/ghi chú kỹ thuật
            cap = re.split(r"(?m)^##+\s", cap)[0].strip()
        else:
            cap = ""
        if vid in seen:
            continue
        text = nz.clean_facebook_text(cap)
        if len(text) < MIN_SECTION_CHARS:
            continue
        seen.add(vid)
        title = _first_line(text, 120) or f"Video TikTok {vid}"
        date = nz.to_iso_date(d)
        meta = {"platform": "tiktok", "video_id": vid}
        dur = _field(content[:500], "Thời lượng")
        if dur:
            meta["duration"] = dur.split("·")[0].strip()[:30]
        sec = nz.make_section(
            text,
            section_id=f"{len(sections)}",
            kind="video",
            title=title,
            date=date,
            url=url,
            author=author,
            meta=meta,
        )
        sections.append(sec)
    # bảng tổng hợp: bổ sung video chưa có khối chi tiết
    for cells in _rows_from_tables(body):
        # | # | Ngày đăng (GMT+7) | Video ID | Caption | Lượt xem | ... | URL |
        if len(cells) < 10:
            continue
        num, date_raw, vid_raw, caption, _v, _l, _c, _s, _d, url = cells[:10]
        vid = vid_raw.strip("` ")
        if not re.match(r"^\d{4,25}$", vid) or "tiktok.com" not in url:
            continue
        if vid in seen:
            continue
        text = nz.clean_facebook_text(caption)
        if len(text) < MIN_SECTION_CHARS:
            continue
        seen.add(vid)
        title = _first_line(text, 120) or f"Video TikTok {vid}"
        sec = nz.make_section(
            text,
            section_id=f"{len(sections)}",
            kind="video",
            title=title,
            date=nz.to_iso_date(date_raw),
            url=url,
            author=author,
            meta={"platform": "tiktok", "video_id": vid},
        )
        sections.append(sec)
    return sections


def parse_tiktok_03(row: dict[str, str], body: str) -> list[dict]:
    """03: khối caption chi tiết (201 video tiêu biểu) – dùng để bổ sung nếu cần (không trùng 02)."""
    sections: list[dict] = []
    for head, content in _split_blocks(body, 3):
        hm = re.match(r"^(\d{4}-\d{2}-\d{2})\s*·.*?ID\s*(\d{6,25})\s*$", head.strip())
        if not hm:
            continue
        date, vid = hm.group(1), hm.group(2)
        tm = _TITLE_MARKER_RE.search(content)
        url = _first_url(content, ("tiktok.com",)) or f"https://www.tiktok.com/@tuyensinhuit/video/{vid}"
        if not tm:
            continue
        cap = _strip_quote(content[tm.end():]).strip()
        text = nz.clean_facebook_text(cap)
        if len(text) < MIN_SECTION_CHARS:
            continue
        sec = nz.make_section(
            text,
            section_id=f"{len(sections)}",
            kind="video",
            title=_first_line(text, 120) or f"Video TikTok {vid}",
            date=nz.to_iso_date(date),
            url=url,
            author="@tuyensinhuit",
            meta={"platform": "tiktok", "video_id": vid},
        )
        sections.append(sec)
    return sections


# =========================================================================== instagram / threads


def parse_instagram(row: dict[str, str], body: str) -> list[dict]:
    """``### 2.1. Bài 1 — dd/mm/yyyy HH:MM — `code` (Loại)`` + ``> caption``."""
    sections: list[dict] = []
    # account hiện hành theo H2 ("## 2. Bài đăng trên @uituniversity ...")
    parts = re.split(r"(?m)^## ", body)
    for part in parts[1:]:
        h2 = part.split("\n", 1)[0]
        acc_m = re.search(r"@([A-Za-z0-9_.]+)", h2)
        if not acc_m:
            continue
        account = acc_m.group(1)
        for head, content in _split_blocks(part, 3):
            hm = re.search(
                r"Bài\s+\d+\s*[—–-]\s*(\d{1,2}/\d{1,2}/\d{4})(?:\s+(\d{1,2}:\d{2}))?\s*[—–-]\s*`([A-Za-z0-9_-]{6,20})`", head
            )
            if not hm:
                continue
            d, tm_, code = hm.group(1), hm.group(2) or "", hm.group(3)
            tm = _TITLE_MARKER_RE.search(content)
            if not tm:
                continue
            cap = _strip_quote(content[tm.end():]).strip()
            # bỏ ghi chú kỹ thuật nếu dính sau khối
            cap = re.split(r"(?m)^##+\s", cap)[0].strip()
            text = nz.clean_facebook_text(cap)
            if len(text) < MIN_SECTION_CHARS:
                continue
            url = _first_url(content, ("instagram.com",)) or f"https://www.instagram.com/p/{code}/"
            sec = nz.make_section(
                text,
                section_id=f"{len(sections)}",
                kind="post",
                title=_first_line(text, 120) or f"Bài đăng Instagram {code}",
                date=nz.to_iso_date(d),
                url=url,
                author=f"@{account}",
                meta={"platform": "instagram", "post_id": code},
            )
            sections.append(sec)
    return sections


def parse_threads(row: dict[str, str], body: str) -> list[dict]:
    """``### 2.1. YYYY-MM-DD HH:MM — `code` — type — N lượt thích`` + ``> nội dung``."""
    sections: list[dict] = []
    parts = re.split(r"(?m)^## ", body)
    for part in parts[1:]:
        h2 = part.split("\n", 1)[0]
        acc_m = re.search(r"@([A-Za-z0-9_.]+)", h2)
        if not acc_m:
            continue
        account = acc_m.group(1)
        for head, content in _split_blocks(part, 3):
            hm = re.match(r"^(?:\d+(?:\.\d+)*\.?\s+)?(\d{4}-\d{2}-\d{2})\s+\d{1,2}:\d{2}\s*[—–-]\s*`([A-Za-z0-9_-]{6,20})`", head.strip())
            if not hm:
                continue
            d, code = hm.group(1), hm.group(2)
            tm = _TITLE_MARKER_RE.search(content)
            if not tm:
                continue
            cap = _strip_quote(content[tm.end():]).strip()
            cap = re.split(r"(?m)^##+\s", cap)[0].strip()
            text = nz.clean_facebook_text(cap)
            if len(text) < MIN_SECTION_CHARS:
                continue
            url = _first_url(content, ("threads.",)) or f"https://www.threads.com/@{account}/post/{code}"
            sec = nz.make_section(
                text,
                section_id=f"{len(sections)}",
                kind="post",
                title=_first_line(text, 120) or f"Bài đăng Threads {code}",
                date=nz.to_iso_date(d),
                url=url,
                author=f"@{account}",
                meta={"platform": "threads", "post_id": code},
            )
            sections.append(sec)
    return sections


# =========================================================================== facebook md (bổ sung)


def _fb_block(block: str, head: str, default_page: str) -> dict | None:
    """Bóc 1 khối ``### Bài N`` / ``#### N.`` → section post (hoặc None nếu không phải bài)."""
    pid_m = re.search(r"\*\*Post ID:\*\*\s*`?(\d+)", block)
    url_m = re.search(r"\*\*(?:Liên kết|URL):\*\*\s*(https?://\S+)", block)
    tm = _TITLE_MARKER_RE.search(block)
    pid = pid_m.group(1) if pid_m else ""
    url = (url_m.group(1).rstrip(".,;") if url_m else "")
    if not (pid or url):
        return None
    if not tm and "```text" not in block:
        return None
    if tm:
        txt = block[tm.end():]
    else:
        m2 = re.search(r"```text\s*\n(.*?)\n```", block, re.S)
        txt = m2.group(1) if m2 else ""
    txt = _strip_quote(txt).strip()
    text = nz.clean_facebook_text(txt)
    if len(text) < MIN_SECTION_CHARS:
        return None
    d = ""
    dm = re.search(r"\*\*(?:Thời gian(?: \(UTC\))?|Thời gian đăng|Ngày đăng):\*\*\s*(.+)", block)
    if dm:
        d = nz.extract_date_from_text(dm.group(1), allow_dmy=True) or nz.to_iso_date(dm.group(1).split()[0])
    page = default_page
    if not url:
        url = f"https://www.facebook.com/{pid}"
    return {
        "post_id": pid,
        "url": url,
        "date": d,
        "text": text,
        "page": page,
        "title": _first_line(text, 120) or _clean_title(head)[:120],
    }


def parse_facebook_md_post_blocks(body: str, default_page: str = "Facebook UIT") -> list[dict]:
    """Các khối bài đăng (``#### N.`` hoặc ``### Bài N``) trong file Facebook md."""
    out: list[dict] = []
    for level in (4, 3):
        blocks = _split_blocks(body, level)
        for head, content in blocks:
            if not re.match(r"^(?:Bài\s+\d+|\d+\.)", head.strip()):
                continue
            b = _fb_block(content, head, default_page)
            if b:
                out.append(b)
        if out:
            break
    return out


# =========================================================================== generic document


_FORUM_TOPIC_HEAD_RE = re.compile(r"^Chủ đề #\d+\b")
_SECTION_SOURCE_RE = re.compile(r"\*\*Nguồn:\*\*\s*(https?://[^\s·]+)")
_SECTION_DATE_RE = re.compile(r"\*\*Ngày:\*\*\s*(\d{4}-\d{2}-\d{2})")


def _section_source(text: str) -> tuple[str, str]:
    """Lấy ``(url, ngày)`` của 1 mục từ dòng ``**Nguồn:** <url> · **Ngày:** YYYY-MM-DD`` (nếu có).

    Với file diễn đàn (mỗi ``## Chủ đề #<id> — ...`` là 1 chủ đề riêng) các dòng này cho URL/ngày
    của chính chủ đề đó thay vì URL cấp file trong manifest.
    """
    head = text[:800]
    mu = _SECTION_SOURCE_RE.search(head)
    md = _SECTION_DATE_RE.search(head)
    url = mu.group(1).rstrip(".,;") if mu else ""
    date = nz.to_iso_date(md.group(1)) if md else ""
    return url, date


def parse_document_sections(body: str, doc_title: str) -> list[dict]:
    """Tách tài liệu social không-theo-bài theo H2 (giữ bảng), bỏ mục ghi chú kỹ thuật.

    Nếu mọi mục H2 đều là chủ đề diễn đàn (``## Chủ đề #<id> — ...``) thì **không gộp** các mục
    ngắn lại: mỗi chủ đề là 1 section riêng, mang URL/ngày của chính chủ đề (``**Nguồn:**`` /
    ``**Ngày:**`` trong khối) để trích dẫn đúng chủ đề thay vì URL cấp file.
    """
    sections: list[dict] = []
    parts = [(None, re.split(r"(?m)^## ", body, maxsplit=1)[0])] if body.strip() else []
    # nếu không có H2 → cả body là 1 section
    ms = list(re.finditer(r"(?m)^## ([^\n]+)\n", body))
    if not ms:
        txt = nz.normalize_text(body)
        if len(txt) >= MIN_DOC_CHARS:
            sections.append(
                {"section_id": "0", "kind": "document", "title": doc_title, "date": "", "url": "", "author": "", "text": txt, "meta": {}}
            )
        return sections

    # phần mở đầu (trước H2 đầu tiên) – thường là giới thiệu ngắn
    pre = body[: ms[0].start()].strip()
    real_parts: list[tuple[str, str]] = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        real_parts.append((m.group(1).strip(), body[m.end():end].strip()))

    # bỏ các mục ghi chú kỹ thuật / giới hạn
    kept: list[tuple[str, str]] = []
    for head, content in real_parts:
        if _TECH_HEADING_RE.search(head):
            continue
        if content:
            kept.append((head, content))

    # file diễn đàn: mọi H2 là "Chủ đề #<id> — ..." → mỗi chủ đề 1 section (không gộp),
    # URL/ngày lấy từ chính khối chủ đề.
    forum_mode = bool(kept) and all(_FORUM_TOPIC_HEAD_RE.match(h) for h, _ in kept)
    if forum_mode:
        for head, content in kept:
            txt = nz.normalize_text(_strip_quotes_only(f"## {head}\n\n{content}"))
            if len(txt) < MIN_DOC_CHARS:
                continue
            url, date = _section_source(content)
            sections.append(
                {
                    "section_id": f"{len(sections)}",
                    "kind": "document",
                    "title": _clean_title(head)[:200] or doc_title,
                    "date": date,
                    "url": url,
                    "author": "",
                    "text": txt,
                    "meta": {"section_heading": _clean_title(head)[:200]},
                }
            )
        if not sections and pre and len(pre) >= MIN_DOC_CHARS:
            txt = nz.normalize_text(pre)
            sections.append(
                {"section_id": "0", "kind": "document", "title": doc_title, "date": "", "url": "", "author": "", "text": txt, "meta": {}}
            )
        return sections

    def _emit(head: str, content: str) -> None:
        txt = nz.normalize_text(_strip_quotes_only(content))
        if len(txt) < MIN_DOC_CHARS:
            return
        sections.append(
            {
                "section_id": f"{len(sections)}",
                "kind": "document",
                "title": _clean_title(head)[:200] or doc_title,
                "date": "",
                "url": "",
                "author": "",
                "text": txt,
                "meta": {"section_heading": _clean_title(head)[:200]},
            }
        )

    # gộp các mục quá ngắn với mục kế tiếp để tránh nhiều chunk rời rạc
    buf_head, buf_txt = "", ""
    for head, content in kept:
        piece = f"## {head}\n\n{content}"
        if not buf_txt:
            buf_head, buf_txt = head, piece
        else:
            buf_txt = buf_txt + "\n\n" + piece
        if len(buf_txt) >= 1800:
            _emit(buf_head, buf_txt)
            buf_head, buf_txt = "", ""
    if buf_txt.strip():
        _emit(buf_head, buf_txt)
    if not sections and pre and len(pre) >= MIN_DOC_CHARS:
        txt = nz.normalize_text(pre)
        sections.append(
            {"section_id": "0", "kind": "document", "title": doc_title, "date": "", "url": "", "author": "", "text": txt, "meta": {}}
        )
    return sections


def _strip_quotes_only(text: str) -> str:
    """Bỏ dòng trích dẫn metadata đầu tài liệu kiểu ``> Thu thập ngày ...`` (giữ nội dung khác)."""
    lines = text.split("\n")
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith(">") and re.search(r"(thu thập|nguồn:|phạm vi:|cấu trúc:|lưu ý:|cách nhóm:|dữ liệu thu thập|snapshot)", s, re.I):
            continue
        out.append(ln)
    return "\n".join(out)


# =========================================================================== router


def _default_author(row: dict[str, str]) -> str:
    fn = row.get("file_name", "")
    plat = (row.get("platform") or "").lower()
    if "uitchannel" in fn:
        return "UIT Channel (@uitchannel)"
    if "uittv" in fn:
        return "UITTV (@UITTV)"
    if plat == "youtube":
        return "YouTube UIT"
    if plat == "tiktok":
        return "@tuyensinhuit"
    if plat == "instagram":
        return "@uituniversity"
    if plat == "facebook":
        return "Facebook UIT"
    if plat == "linkedin":
        return "LinkedIn UIT"
    return "Mạng xã hội UIT"


def _process_row(
    row: dict[str, str],
    raw_dir: Path,
    date_map: dict[str, str],
    fb_json_ids: set[str],
    fb_json_urls: set[str],
) -> tuple[str, list[dict], dict[str, Any]]:
    """Trả về ``(status, sections, meta)``; status ∈ parsed|skip|empty|failed."""
    rel = row["file_name"]
    group = (row.get("social_group") or "").strip()
    src = raw_dir / rel
    if not src.exists():
        raise FileNotFoundError(f"thiếu file {rel}")
    raw = src.read_text(encoding="utf-8")
    fm, body = nz.parse_frontmatter(raw)
    doc_title = _clean_title(row.get("title") or fm.get("title") or Path(rel).stem)
    author = _default_author(row)

    if group in SKIP_GROUPS:
        return "skip", [], {"reason": f"nhóm {group} không đưa vào RAG"}
    if group == "youtube_transcript":
        return "parsed", parse_youtube_transcripts(row, body, date_map, author), {}
    if group == "youtube_description":
        return "parsed", parse_youtube_descriptions(row, body, author), {}
    if group == "tiktok":
        fn = Path(rel).name
        if re.match(r"^02[abc]_", fn):
            return "parsed", parse_tiktok_list_tables(row, body), {}
        if fn.startswith("05_"):
            return "parsed", parse_tiktok_05(row, body), {}
        if fn.startswith("03_"):
            # caption chi tiết 201 video đã có trong 02a-c → bỏ để tránh trùng nội dung
            return "skip", [], {"reason": "03 caption chi tiết trùng 02a-c (giữ 02a-c)"}
        # 01, 02, 04, 06: hồ sơ / index / phân tích / kênh khác → document
        secs = parse_document_sections(body, doc_title)
        return ("parsed" if secs else "empty"), secs, {}
    if group == "instagram_posts_md":
        secs = parse_instagram(row, body)
        return ("parsed" if secs else "empty"), secs, {}
    if group == "threads_posts_md":
        secs = parse_threads(row, body)
        return ("parsed" if secs else "empty"), secs, {}
    if group == "facebook_posts_md":
        blocks = parse_facebook_md_post_blocks(body, author)
        extra = [
            b
            for b in blocks
            if not ((b["post_id"] and b["post_id"] in fb_json_ids) or (b["url"].rstrip("/") in fb_json_urls))
        ]
        if not extra:
            return "skip", [], {"reason": f"{len(blocks)} bài đều đã có trong posts.jsonl"}
        secs = []
        for b in extra:
            secs.append(
                nz.make_section(
                    b["text"],
                    section_id=f"{len(secs)}",
                    kind="post",
                    title=b["title"],
                    date=b["date"],
                    url=b["url"],
                    author=b["page"],
                    meta={"post_id": b["post_id"], "platform": "facebook"},
                )
            )
        return "parsed", secs, {"n_blocks": len(blocks), "n_extra": len(extra)}
    if group == "other":
        secs = parse_document_sections(body, doc_title)
        if not secs:
            return "empty", [], {"reason": "không tách được mục nội dung"}
        url = row.get("source_url") or ""
        for s in secs:
            if not s.get("url"):
                s["url"] = url
        return "parsed", secs, {}
    # nhóm lạ → document
    secs = parse_document_sections(body, doc_title)
    if secs:
        for s in secs:
            if not s.get("url"):
                s["url"] = row.get("source_url") or ""
        return "parsed", secs, {}
    return "empty", [], {"reason": f"nhóm {group} không có nội dung"}


def run(
    raw_dir: Path | None = None,
    interim_dir: Path | None = None,
    *,
    source_data_dir: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir or RAW_DIR)
    interim_dir = Path(interim_dir or INTERIM_DIR)
    source_data_dir = Path(source_data_dir) if source_data_dir else SOURCE_DATA_DIR
    out_dir = interim_dir / "social"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [r for r in iio.load_raw_manifest(raw_dir) if r.get("source_kind") == "social"]
    rows.sort(key=lambda r: r["file_name"])
    if limit:
        rows = rows[:limit]

    date_map = _build_youtube_date_map(raw_dir, source_data_dir)

    # các bài Facebook đã có trong posts.jsonl (để file md không sinh trùng)
    fb_json_ids: set[str] = set()
    fb_json_urls: set[str] = set()
    posts_path = raw_dir / "facebook" / "posts.jsonl"
    if posts_path.exists():
        for line in posts_path.open("r", encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if o.get("post_id"):
                fb_json_ids.add(str(o["post_id"]))
            if o.get("url"):
                fb_json_urls.add(str(o["url"]).rstrip("/"))

    logger.info("parse_social: %d file social | date_map=%d video_id", len(rows), len(date_map))
    stats: dict[str, Any] = {
        "total": len(rows),
        "ok": 0,
        "failed": 0,
        "skip": 0,
        "empty": 0,
        "sections": 0,
        "by_group": {},
        "by_kind": {},
        "errors": [],
    }
    entries: list[dict[str, Any]] = []
    by_group_secs: Counter = Counter()
    by_kind: Counter = Counter()
    skipped: list[dict[str, str]] = []

    for row in rows:
        rel = row["file_name"]
        group = row.get("social_group") or ""
        try:
            status, sections, meta = _process_row(row, raw_dir, date_map, fb_json_ids, fb_json_urls)
            if status == "skip":
                stats["skip"] += 1
                skipped.append({"file": rel, "group": group, "reason": str(meta.get("reason", ""))})
                logger.info("skip %s (%s): %s", rel, group, meta.get("reason", ""))
                continue
            if status == "empty" or not sections:
                stats["empty"] += 1
                stats["by_group"].setdefault(group, {"ok": 0, "empty": 0, "sections": 0})
                stats["by_group"][group]["empty"] += 1
                logger.warning("không có section: %s (%s) – %s", rel, group, meta.get("reason", ""))
                continue

            stem = Path(rel).stem
            interim_rel = f"social/{stem}.json"
            # sắp section_id tuần tự
            for i, s in enumerate(sections):
                s["section_id"] = str(i)
                if not s.get("url"):
                    s["url"] = row["source_url"]
                by_kind[s.get("kind", "document")] += 1
            payload = iio.make_doc(
                source_type="web",
                source_url=row["source_url"],
                title=doc_title_of(row),
                published_date=nz.to_iso_date(row.get("published_date") or ""),
                category=(row.get("category") or "").strip(),
                sections=sections,
                platform=(row.get("platform") or "").strip(),
                social_group=group,
                meta={"raw_file": rel, **{k: v for k, v in meta.items() if k in ("n_blocks", "n_extra")}},
            )
            iio.write_interim_doc(interim_rel, payload, interim_dir)
            entry = iio.make_manifest_entry(
                row,
                source_url=row["source_url"],
                title=payload["title"],
                published_date=payload["published_date"],
                category=payload["category"],
                interim_file=interim_rel,
                payload=payload,
            )
            entry["platform"] = (row.get("platform") or "").strip()
            entry["social_group"] = group
            entries.append(entry)
            stats["ok"] += 1
            stats["sections"] += len(sections)
            by_group_secs[group] += len(sections)
            stats["by_group"].setdefault(group, {"ok": 0, "empty": 0, "sections": 0})
            stats["by_group"][group]["ok"] += 1
            stats["by_group"][group]["sections"] += len(sections)
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            stats["errors"].append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})
            logger.error("social lỗi: %s – %s", rel, exc)

    frag = iio.write_manifest_fragment("social", entries, interim_dir)
    stats["manifest_fragment"] = str(frag)
    stats["by_kind"] = dict(by_kind)
    stats["skipped_files"] = skipped
    return stats


def doc_title_of(row: dict[str, str]) -> str:
    t = _clean_title(row.get("title") or "")
    return t or Path(row.get("file_name", "social")).stem


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parse social md → interim (multi-section)")
    ap.add_argument("--limit", type=int, default=None)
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
    stats = run(limit=args.limit)
    printable = {k: v for k, v in stats.items() if k not in ("errors", "skipped_files")}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    for e in stats["errors"][:20]:
        print("  ERROR:", e["file"], "|", e["error"][:200])
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
