"""Chuẩn bị ``data/raw/`` (hợp đồng đầu vào của Bước 2) từ dữ liệu đã thu thập ở Bước 1.

Dữ liệu Bước 1 nằm ở ``SOURCE_DATA_DIR`` (mặc định ``../data``, chỉ ĐỌC – không bao giờ
sửa/xoá). Script này *dàn dựng* (stage) lại thành đúng cấu trúc AGENTS.md yêu cầu:

    data/raw/
    ├── manifest.csv            # file_name, source_url, published_date, category
    ├── pdfs/<file>.pdf         # COPY từ data/pdfs/ (bản gốc giữ nguyên)
    ├── web/<name>.json         # nội dung web đã bóc (raw, chưa làm sạch sâu)
    ├── facebook/posts.jsonl    # {url, date, text, author, post_id, page, ...}
    └── social/<name>.md        # bài social dạng markdown gốc (kèm frontmatter)

Nguyên tắc:
* KHÔNG sửa bất kỳ file nào trong ``SOURCE_DATA_DIR``.
* Idempotent: chạy lại chỉ ghi đè file do chính nó sinh ra (``manifest.csv``, ``web/*``,
  ``social/*``, ``facebook/posts.jsonl``); PDF đã có thì bỏ qua.
* Dedupe ``source_url`` / ``post_id`` (giữ bản mới nhất, log cảnh báo).
* Mọi URL trong manifest là duy nhất; khi trùng thì thêm fragment ``#<kind>-<n>``.

Chạy: ``python -m data_pipeline.stage_raw`` (hoặc tự động gọi từ ``parsers.run_all``).
"""

from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from shared import config
from shared.config import (
    INTERIM_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    SOURCE_DATA_DIR,
    VECTOR_STORE_DIR,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- helpers

MANIFEST_COLUMNS = ["file_name", "source_url", "published_date", "category"]

#: Khoá nguồn trong manifest (cột ``source_kind`` bổ sung, không bắt buộc bởi AGENTS.md).
KIND_PDF = "pdf"
KIND_WEB = "web"
KIND_FACEBOOK = "facebook"


def slugify(text: str, max_len: int = 60) -> str:
    """Slug ASCII an toàn cho tên file (bỏ dấu tiếng Việt, chỉ a-z0-9-_)."""
    t = unicodedata.normalize("NFD", text or "")
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = t.replace("đ", "d").replace("Đ", "D")
    t = re.sub(r"[^a-zA-Z0-9]+", "-", t).strip("-").lower()
    if not t:
        t = "item"
    return t[:max_len].strip("-") or "item"


def short_hash(text: str, n: int = 8) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:n]


def _norm_url_key(url: str) -> str:
    """Chuẩn hoá URL để so trùng (bỏ trailing slash, lowercase host; GIỮ fragment).

    Fragment được giữ vì staging dùng fragment (``#...``) để phân biệt các file
    curated/part dùng chung URL gốc – khi đó chúng là các manifest row hợp lệ khác nhau.
    """
    u = (url or "").strip()
    if not u:
        return ""
    p = urlparse(u)
    netloc = p.netloc.lower()
    path = p.path.rstrip("/") or "/"
    query = f"?{p.query}" if p.query else ""
    frag = f"#{p.fragment}" if p.fragment else ""
    return f"{p.scheme.lower()}://{netloc}{path}{query}{frag}"


def _is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", (s or "").strip(), re.I))


def _chunk_name(prefix: str, idx: int, ext: str) -> str:
    return f"{prefix}_{idx:04d}.{ext}"


# --------------------------------------------------------------------------- source loaders


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("JSONL lỗi %s:%d – bỏ qua (%s)", path.name, i, exc)
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _read_frontmatter_md(path: Path) -> tuple[dict, str]:
    from data_pipeline.parsers.normalize import parse_frontmatter

    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_frontmatter(text)


# --------------------------------------------------------------------------- staging: PDFs

#: Map portal thư mục trong data/pdfs → prefix file_name trong data/raw/pdfs.
def stage_pdfs(source_dir: Path, raw_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """Copy toàn bộ PDF từ ``SOURCE_DATA_DIR/pdfs`` vào ``data/raw/pdfs``.

    Trả về ``(manifest_rows, url_to_relpath)``.
    """
    pdf_src = source_dir / "pdfs"
    out_dir = raw_dir / "pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pdf_src / "pdf_manifest.json"
    rows: list[dict] = []
    url_to_rel: dict[str, str] = {}
    if not manifest_path.exists():
        logger.error("Không tìm thấy pdf_manifest.json trong %s", pdf_src)
        return rows, url_to_rel
    pm = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = pm.get("files") or []
    copied = skipped = missing = 0
    # file_path trong manifest có dạng "data/pdfs/<portal>/<name>.pdf" (tương đối với gốc dự án cũ)
    for i, rec in enumerate(files, 1):
        fp = (rec.get("file_path") or "").replace("\\", "/")
        m = re.search(r"data/pdfs/(.+)$", fp)
        rel_under_pdfs = m.group(1) if m else os.path.basename(fp)
        src = pdf_src / rel_under_pdfs
        if not src.exists():
            # thử tìm theo basename
            cand = list(pdf_src.rglob(os.path.basename(fp)))
            src = cand[0] if cand else src
        if not src.exists():
            missing += 1
            logger.warning("Thiếu file PDF nguồn: %s (url=%s)", fp, rec.get("url"))
            continue
        portal = (rec.get("portal") or "other").strip() or "other"
        # tên file trong raw: <portal>__<basename>  (giữ tên gốc để truy vết)
        dest_name = f"{portal}__{src.name}"
        # tránh đụng tên
        if (out_dir / dest_name).exists() and (out_dir / dest_name).stat().st_size != src.stat().st_size:
            dest_name = f"{portal}__{short_hash(fp)}_{src.name}"
        dest = out_dir / dest_name
        if dest.exists() and dest.stat().st_size == src.stat().st_size:
            skipped += 1
        else:
            shutil.copy2(src, dest)
            copied += 1
        url = (rec.get("url") or "").strip()
        rel = f"pdfs/{dest_name}"
        url_to_rel[url] = rel
        rows.append(
            {
                "file_name": rel,
                "source_url": url,
                "published_date": "",  # điền sau nếu suy ra được từ ngày trong tài liệu
                "category": "Quy chế - Văn bản" if rec.get("source", "").startswith("regulations") else (
                    "Thông báo" if rec.get("source") == "announcements_attachment" else "Tài liệu PDF"
                ),
                "source_kind": KIND_PDF,
                "title": (rec.get("title") or "").strip(),
                "portal": portal,
                "source_dataset": rec.get("source") or "",
                "has_text_manifest": bool(rec.get("has_text")),
                "page_count": rec.get("page_count"),
            }
        )
    logger.info(
        "PDF staging: tổng %d – copy %d, đã có %d, thiếu nguồn %d", len(files), copied, skipped, missing
    )
    return rows, url_to_rel


# --------------------------------------------------------------------------- staging: web (regulations html + announcements + curated)

_DATE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|T[2-7]|Th\s?\d|CN)\s*,?\s*)?"
    r"(\d{1,2})/(\d{1,2})/(\d{4})(?:\s*-\s*\d{1,2}:\d{2})?\s*\n+"
)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)]+)\)")
_ATT_SECTION_RE = re.compile(r"\n*##\s*Nội dung tệp đính kèm\s*\(([^)]+)\)\s*\n+", re.S)
_FILE_ONLY_RE = re.compile(r"(?i)^(?:các\s+)?(?:tập tin|file)\s+đính\s+kèm\s*:?\s*$")
_BOILER_SENT_RE = re.compile(
    r"(?i)(?:xem\s+(?:file|chi tiết|thông báo|nội dung|bài viết)[^.\n]{0,60}(?:đính kèm|tại đây|file)"
    r"|(?:các\s+)?file\s+đính\s+kèm"
    r"|vui lòng xem"
    r"|tải\s+(?:file|mẫu)"
    r"|thông tin chi tiết vui lòng xem"
    r"|chi tiết vui lòng xem)"
)


def clean_html_regulation_content(content: str) -> str:
    """Bóc nội dung web regulation (html) khỏi tiền tố ngày & link phụ, bỏ dòng 'File đính kèm:'."""
    c = content or ""
    c = _DATE_PREFIX_RE.sub("", c, count=1)
    c = _MD_LINK_RE.sub(lambda m: m.group(1) if m.group(1).strip() else "", c)
    lines: list[str] = []
    for line in c.split("\n"):
        s = line.strip()
        if _FILE_ONLY_RE.match(s):
            continue
        # dòng chỉ là tên file đính kèm (vd "69_kh_dhcntt.pdf") → bỏ
        if re.fullmatch(r"[\w\-.()\[\]%]+\.(?:pdf|doc|docx|xls|xlsx|zip|rar|pptx?)", s, re.I):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def _residual_len(text: str) -> int:
    """Độ dài phần chữ 'thật' sau khi bỏ câu boilerplate đính kèm."""
    t = _BOILER_SENT_RE.sub("", text or "")
    return len(re.sub(r"[\s\-–—*_>#|]+", "", t))


def _parse_ann_content(content: str) -> tuple[str, str, bool, str]:
    """Tách announcement content thành (base_text, attachment_text, is_scan, attachment_fname)."""
    c = content or ""
    m = _ATT_SECTION_RE.search(c)
    if not m:
        return c.strip(), "", False, ""
    base = c[: m.start()].strip()
    rest = c[m.end():].strip()
    fname = (m.group(1) or "").strip()
    is_scan = ("dạng ảnh/scan" in rest) or ("không trích xuất được văn bản" in rest)
    # bỏ dòng italic mô tả scan
    rest = re.sub(r"^_?Tệp PDF[^\n]*_?\s*$", "", rest, flags=re.M).strip()
    return base, rest, is_scan, fname


def stage_web(
    source_dir: Path,
    raw_dir: Path,
    pdf_url_to_rel: dict[str, str],
    reserved_urls: set[str] | None = None,
    social_reserved: set[str] | None = None,
) -> tuple[list[dict], list[str]]:
    """Dàn dựng nội dung web từ 06 (regulations) + 07 (announcements) + 00–05 (curated).

    Trả về ``(manifest_rows, warnings)``. Mỗi manifest row có ``file_name`` dạng
    ``web/<name>.json``; file JSON chứa ``title, content (raw), published_date, source_url,
    category, source_kind, portal, attachments, ...``.

    Quy ước dedupe:
    * regulation_html + announcement cùng source_url → gộp thành 1 bản (giữ nội dung
      đầy đủ hơn; nếu announcement có text đính kèm thì nối vào).
    * regulation_pdf → KHÔNG thành row web (đã có row PDF theo ``pdf_url``); manifest
      ``pdf_manifest.json`` chứa chúng.
    * Trang HTML chỉ là "vỏ" (chỉ có câu 'xem file đính kèm' + link file) và có PDF
      đính kèm → bỏ (PDF đã có row riêng) – tránh chunk rác.
    """
    out_dir = raw_dir / "web"
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    rows: list[dict] = []

    regs = _load_jsonl(source_dir / "06_toan_bo_quy_che_van_ban" / "regulations.jsonl")
    anns = _load_jsonl(source_dir / "07_toan_bo_thong_bao" / "announcements.jsonl")
    ann_by_url: dict[str, dict] = {}
    for a in anns:
        ann_by_url[_norm_url_key(a.get("source_url", ""))] = a

    html_recs = [r for r in regs if (r.get("doc_type") or "") == "regulation_html"]

    # ---- (1) HTML regulation records (có thể gộp với announcement)
    used_urls: set[str] = set()
    reserved = {_norm_url_key(u) for u in (reserved_urls or set())} | {
        _norm_url_key(u) for u in pdf_url_to_rel
    }
    social_reserved = {_norm_url_key(u) for u in (social_reserved or set())}
    web_items: list[dict] = []
    cats_merged = cats_html = cats_ann = cats_wrap = 0
    for r in html_recs:
        url = (r.get("source_url") or "").strip()
        if not url:
            continue
        key = _norm_url_key(url)
        ann = ann_by_url.get(key)
        html_clean = clean_html_regulation_content(r.get("content") or "")
        if ann is not None:
            ann_base, ann_att, ann_scan, ann_fname = _parse_ann_content(ann.get("content") or "")
            base = html_clean if len(html_clean) >= len(ann_base) else ann_base
            body = base
            if ann_att and not ann_scan:
                body = (base + "\n\n" + ann_att).strip()
            pub = _date_prefix_to_iso(r.get("content") or "") or (ann.get("published_date") or "")
            item = {
                "title": (r.get("title") or ann.get("title") or "").strip(),
                "content": body,
                "published_date": pub,
                "source_url": url,
                "category": "Quy chế - Văn bản",
                "portal": r.get("portal") or ann.get("portal") or "",
                "attachments": ann.get("attachments") or [],
                "announcement_category": ann.get("category") or "",
                "merged_from": ["regulation_html", "announcement"],
                "source_id": r.get("id") or "",
            }
            cats_merged += 1
        else:
            has_pdf = bool(r.get("pdf_url")) or bool(
                re.search(r"\.(?:pdf|doc|docx)\b", r.get("content") or "", re.I)
            )
            if has_pdf and _residual_len(html_clean) < 60:
                cats_wrap += 1
                continue
            item = {
                "title": (r.get("title") or "").strip(),
                "content": html_clean,
                "published_date": _date_prefix_to_iso(r.get("content") or ""),
                "source_url": url,
                "category": "Quy chế - Văn bản",
                "portal": r.get("portal") or "",
                "attachments": [r["pdf_url"]] if r.get("pdf_url") else [],
                "announcement_category": "",
                "merged_from": ["regulation_html"],
                "source_id": r.get("id") or "",
                "pdf_url": r.get("pdf_url") or "",
            }
            cats_html += 1
        used_urls.add(key)
        web_items.append(item)

    # ---- (2) Announcements không trùng html
    for a in anns:
        url = (a.get("source_url") or "").strip()
        if not url:
            continue
        key = _norm_url_key(url)
        if key in used_urls:
            continue
        base, att_text, is_scan, fname = _parse_ann_content(a.get("content") or "")
        att_urls = a.get("attachments") or []
        in_pdf_store = any(u in pdf_url_to_rel for u in att_urls)
        if in_pdf_store and _residual_len(base) < 80:
            cats_wrap += 1
            continue
        body = base
        if att_text and not is_scan:
            body = (base + "\n\n" + att_text).strip()
        item = {
            "title": (a.get("title") or "").strip(),
            "content": body,
            "published_date": (a.get("published_date") or "").strip(),
            "source_url": url,
            "category": "Thông báo - Sự kiện",
            "portal": a.get("portal") or "",
            "attachments": att_urls,
            "announcement_category": a.get("category") or "",
            "merged_from": ["announcement"],
            "source_id": a.get("id") or "",
        }
        used_urls.add(key)
        web_items.append(item)
        cats_ann += 1

    logger.info(
        "Web staging từ 06/07: html=%d, merged(html+ann)=%d, ann=%d, bỏ vỏ đính kèm=%d",
        cats_html, cats_merged, cats_ann, cats_wrap,
    )

    # ---- (3) Curated overview files 00–05 (markdown tổng hợp tay)
    curated_files: list[Path] = []
    root00 = source_dir / "00_tong_quan_uit.md"
    if root00.exists():
        curated_files.append(root00)
    for sub in (
        "01_hoc_vu_dao_tao",
        "02_cong_tac_sinh_vien_hoc_bong_ktx",
        "03_tuyen_sinh_hoc_phi_oep",
        "04_sau_khoa_chuyen_mon",
        "05_co_so_vat_chat_thu_vien_clb_mxh",
    ):
        curated_files.extend(sorted((source_dir / sub).glob("*.md")))
    curated_added = 0
    for f in curated_files:
        meta, body = _read_frontmatter_md(f)
        urls = meta.get("source_urls") or []
        if isinstance(urls, str):
            urls = [urls]
        # chọn URL chưa dùng: ưu tiên URL đầu tiên chưa nằm trong manifest khác (web/pdf/social)
        chosen = ""
        for u in urls:
            if (
                _is_url(u)
                and _norm_url_key(u) not in used_urls
                and _norm_url_key(u) not in reserved
                and _norm_url_key(u) not in social_reserved
            ):
                chosen = u.strip()
                break
        if not chosen:
            # mọi URL đã dùng (vd 2 file curated quy chế trùng URL với 06/pdf) → dùng fragment phân biệt
            base_url = next((u for u in urls if _is_url(u)), "")
            if base_url:
                chosen = base_url.split("#")[0] + f"#curated-{slugify(f.stem, 30)}"
                warnings.append(
                    f"curated {f.name}: mọi source_url trùng với 06/07 → gán URL fragment {chosen}"
                )
            else:
                chosen = f"https://uit.edu.vn/curated/{slugify(f.stem, 50)}"
                warnings.append(f"curated {f.name}: không có source_url → gán URL tổng hợp {chosen}")
        used_urls.add(_norm_url_key(chosen))
        item = {
            "title": (meta.get("title") or f.stem).strip(),
            "content": body,
            "published_date": (meta.get("crawled_at") or "").strip(),
            "source_url": chosen,
            "category": (meta.get("category") or "Tổng quan").strip(),
            "portal": "curated",
            "attachments": [],
            "announcement_category": "",
            "merged_from": ["curated"],
            "source_id": f.stem,
            "curated_file": f.name,
        }
        web_items.append(item)
        curated_added += 1
    logger.info("Web staging curated 00–05: %d file", curated_added)

    # ---- (4) Ghi file web/*.json + manifest rows
    for idx, item in enumerate(web_items, 1):
        # slug file_name theo category + title slug + hash url
        cat_slug = slugify(item.get("category", "web"), 24)
        name_slug = slugify(item.get("title", "doc"), 40)
        fname = f"web/{idx:04d}_{cat_slug}__{name_slug}_{short_hash(item['source_url'])}.json"
        out = {
            "title": item["title"],
            "content": item["content"],
            "published_date": item.get("published_date", ""),
            "source_url": item["source_url"],
            "category": item.get("category", ""),
            "source_kind": KIND_WEB,
            "portal": item.get("portal", ""),
            "attachments": item.get("attachments") or [],
            "announcement_category": item.get("announcement_category", ""),
            "merged_from": item.get("merged_from") or ["web"],
            "source_id": item.get("source_id", ""),
            "curated_file": item.get("curated_file", ""),
        }
        p = raw_dir / fname
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        rows.append(
            {
                "file_name": fname,
                "source_url": item["source_url"],
                "published_date": item.get("published_date", ""),
                "category": item.get("category", ""),
                "source_kind": KIND_WEB,
                "title": item["title"],
                "portal": item.get("portal", ""),
                "source_dataset": ",".join(item.get("merged_from") or ["web"]),
            }
        )
    return rows, warnings


def _date_prefix_to_iso(content: str) -> str:
    m = _DATE_PREFIX_RE.match(content or "")
    if not m:
        return ""
    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return datetime(y, mo, d).strftime("%Y-%m-%d")
    except ValueError:
        return ""


# --------------------------------------------------------------------------- staging: Facebook posts

_FB_MD_DATE_RE = re.compile(r"\*\*(?:Thời gian(?: \(UTC\+7\)| \(UTC\)| đăng)?[^*]*)\*\*\s*([0-9]{4}-[0-9]{2}-[0-9]{2}[^\n<]*)")
_FB_POSTID_RE = re.compile(r"\*\*Post ID:?\*\*:?\s*`?(\d+)")
_FB_LINK_RE = re.compile(r"\*\*(?:Liên kết|URL|URL reel):?\*\*:?\s*(\S+)")
_PFID_RE = re.compile(r"/posts/(pfbid[0-9A-Za-z]+)")


def _clean_fb_message(msg: str) -> str:
    from data_pipeline.parsers.normalize import clean_facebook_text

    return clean_facebook_text(msg or "")


def _fb_post_id_from_url(url: str) -> str:
    m = re.search(r"/(?:posts|reel|videos)/[^/]*?(\d{8,})", url or "")
    if m:
        return m.group(1)
    m = _PFID_RE.search(url or "")
    return m.group(1) if m else ""


def load_facebook_posts_from_json(source_dir: Path) -> list[dict]:
    """Nạp toàn bộ bài đăng FB từ 4 nguồn JSON đã thu thập (fanpage, tuyensinh, tuoitre, pages)."""
    posts: list[dict] = []
    social_raw = source_dir / "08_mang_xa_hoi"

    # 1) UIT.Fanpage (10 bài gần nhất)
    p = social_raw / "facebook" / "uit_fanpage_extracted.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        author = "UIT Fanpage"
        for x in j.get("posts") or []:
            url = (x.get("url") or "").strip()
            pid = str(x.get("post_id") or _fb_post_id_from_url(url))
            ts = x.get("creation_time")
            date = ""
            if ts and str(ts).isdigit():
                date = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            if not date:
                date = (x.get("creation_time_iso") or "")[:10]
            posts.append(
                {
                    "post_id": pid,
                    "url": url,
                    "date": date,
                    "datetime_utc": x.get("creation_time_iso") or "",
                    "text": _clean_fb_message(x.get("message") or ""),
                    "author": author,
                    "page_url": "https://www.facebook.com/UIT.Fanpage",
                    "source": "uit_fanpage_extracted.json",
                }
            )

    # 2) TuyenSinh.UIT (17 bài)
    p = social_raw / "_raw" / "facebook" / "facebook_tuyensinh_extracted.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        author = "Tuyển sinh UIT"
        for x in j.get("posts") or []:
            url = (x.get("reel_url") or x.get("video_url") or "").strip()
            pid = str(x.get("post_id") or _fb_post_id_from_url(url))
            ts = x.get("creation_time")
            date = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d") if ts and str(ts).isdigit() else ""
            if not date:
                date = (x.get("created_time_vn") or "")[:10]
            posts.append(
                {
                    "post_id": pid,
                    "url": url,
                    "date": date,
                    "datetime_utc": "",
                    "text": _clean_fb_message(x.get("message") or ""),
                    "author": author,
                    "page_url": "https://www.facebook.com/TuyenSinh.UIT/",
                    "source": "facebook_tuyensinh_extracted.json",
                }
            )

    # 3) Tuổi trẻ UIT (26 bài)
    p = social_raw / "_raw" / "facebook" / "tuoitre_extracted.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        author = (j.get("page") or {}).get("name") or "Tuổi trẻ UIT"
        for x in j.get("posts") or []:
            url = (x.get("url") or x.get("source_url") or "").strip()
            pid = str(x.get("post_id") or _fb_post_id_from_url(url))
            ts = x.get("creation_time")
            date = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d") if ts and str(ts).isdigit() else ""
            if not date:
                date = (x.get("date_vn") or "")[:10]
            posts.append(
                {
                    "post_id": pid,
                    "url": url,
                    "date": date,
                    "datetime_utc": "",
                    "text": _clean_fb_message(x.get("text") or ""),
                    "author": author,
                    "page_url": "https://www.facebook.com/tuoitre.uit/",
                    "source": "tuoitre_extracted.json",
                }
            )

    # 4) 28 trang khoa/CLB (265 bài)
    p = social_raw / "_raw" / "facebook" / "fb_pages_data.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        for key, pg in j.items():
            if not isinstance(pg, dict):
                continue
            author = pg.get("name") or key
            for x in pg.get("posts") or []:
                url = (x.get("permalink") or "").strip()
                pid = str(x.get("post_id") or _fb_post_id_from_url(url))
                ts = x.get("creation_time")
                date = ""
                if ts and str(ts).isdigit():
                    date = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
                if not date:
                    date = (x.get("created_at") or "")[:10]
                posts.append(
                    {
                        "post_id": pid,
                        "url": url,
                        "date": date,
                        "datetime_utc": x.get("created_at") or "",
                        "text": _clean_fb_message(x.get("text") or ""),
                        "author": author,
                        "page_url": pg.get("url") or "",
                        "source": "fb_pages_data.json",
                    }
                )
    logger.info("Facebook JSON: nạp %d bài từ 4 nguồn", len(posts))
    return posts


def stage_facebook(source_dir: Path, raw_dir: Path) -> tuple[list[dict], list[str]]:
    """Tạo ``data/raw/facebook/posts.jsonl`` (schema tối thiểu url, date, text, author) + manifest rows.

    Dedupe theo ``post_id`` (và theo ``url`` chuẩn hoá): giữ bản có ``date`` mới nhất;
    nếu hoà thì giữ bản đầu (nguồn JSON gốc). KHÔNG sửa ``source_dir``.
    """
    warnings: list[str] = []
    out_dir = raw_dir / "facebook"
    out_dir.mkdir(parents=True, exist_ok=True)
    posts = load_facebook_posts_from_json(source_dir)

    # require url/date/text/author; bỏ post rỗng text
    kept: list[dict] = []
    dropped_empty = 0
    for p in posts:
        if not (p.get("url") or "").strip():
            warnings.append(f"FB post thiếu url (post_id={p.get('post_id')}) → bỏ")
            continue
        if not (p.get("text") or "").strip():
            dropped_empty += 1
            continue
        if not (p.get("author") or "").strip():
            p["author"] = "UIT Facebook"
        if not p.get("date"):
            p["date"] = ""
        kept.append(p)

    # dedupe: post_id ưu tiên, sau đó url chuẩn hoá
    def _pick_newer(a: dict, b: dict) -> dict:
        da, db = a.get("date") or "", b.get("date") or ""
        return a if da >= db else b

    by_pid: dict[str, dict] = {}
    duplicates = 0
    for p in kept:
        pid = (p.get("post_id") or "").strip()
        uk = _norm_url_key(p["url"])
        key = pid or uk
        if key in by_pid:
            old = by_pid[key]
            if _norm_url_key(old["url"]) == uk or pid:
                duplicates += 1
                by_pid[key] = _pick_newer(old, p)
                continue
        by_pid[key] = p
    # dedupe theo url chuẩn hoá (bài khác post_id nhưng cùng url)
    by_url: dict[str, dict] = {}
    for p in by_pid.values():
        uk = _norm_url_key(p["url"]) + "#" + (p.get("post_id") or "")
        if uk in by_url:
            duplicates += 1
            by_url[uk] = _pick_newer(by_url[uk], p)
        else:
            by_url[uk] = p
    deduped: list[dict] = []
    seen_urls: set[str] = set()
    for p in by_url.values():
        uk = _norm_url_key(p["url"])
        if uk in seen_urls:
            duplicates += 1
            continue
        seen_urls.add(uk)
        deduped.append(p)
    if duplicates:
        warnings.append(f"Facebook: phát hiện {duplicates} bản trùng (post_id/url) → giữ bản mới nhất")
    logger.info(
        "Facebook staging: nạp %d, bỏ rỗng %d, dedupe %d, còn %d",
        len(posts), dropped_empty, duplicates, len(deduped),
    )

    # Ghi posts.jsonl (khoá chuẩn: url, date, text, author + post_id, page_url, datetime_utc, source)
    out_path = out_dir / "posts.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for p in deduped:
            rec = {
                "post_id": p.get("post_id") or "",
                "url": p["url"],
                "date": p.get("date") or "",
                "datetime_utc": p.get("datetime_utc") or "",
                "text": p["text"],
                "author": p["author"],
                "page_url": p.get("page_url") or "",
                "source": p.get("source") or "",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rows: list[dict] = []
    for p in deduped:
        rows.append(
            {
                "file_name": "facebook/posts.jsonl",
                "source_url": p["url"],
                "published_date": p.get("date") or "",
                "category": "Mạng xã hội - Facebook",
                "source_kind": KIND_FACEBOOK,
                "title": "",
                "portal": "facebook",
                "source_dataset": "facebook_posts",
                "post_id": p.get("post_id") or "",
            }
        )
    return rows, warnings


# --------------------------------------------------------------------------- staging: social markdown

#: Các file social md (08_mang_xa_hoi) được dàn dựng vào data/raw/social/.
#: Trừ file "chỉ mục/ghi chú kỹ thuật" vẫn giữ (parser web sẽ lọc bớt noise theo category).
_SOCIAL_SKIP_PREFIX = ("desktop.ini",)


def stage_social(source_dir: Path, raw_dir: Path) -> tuple[list[dict], list[str]]:
    """Copy các file .md social (facebook/youtube/tiktok/instagram/linkedin/khac + 00 tổng hợp)
    vào ``data/raw/social/`` kèm cột manifest; gán source_url riêng cho từng file.

    Quy tắc URL (đảm bảo duy nhất trong manifest):
    * Lấy URL đầu tiên trong ``source_urls`` chưa bị file khác chiếm.
    * Nếu hết URL trống (file transcript/part dùng chung kênh/playlist), dùng URL bài đầu tiên
      trong thân bài (YouTube watch URL / TikTok video URL) nếu có; nếu không có, dùng URL kênh
      + fragment ``#<file-stem>`` (duy nhất) và ghi cảnh báo.
    """
    warnings: list[str] = []
    out_dir = raw_dir / "social"
    out_dir.mkdir(parents=True, exist_ok=True)
    social_root = source_dir / "08_mang_xa_hoi"
    files: list[Path] = []
    top = social_root / "00_tong_hop_du_lieu_mang_xa_hoi_uit.md"
    if top.exists():
        files.append(top)
    for sub in ("facebook", "youtube", "tiktok", "instagram", "linkedin", "khac"):
        files.extend(sorted((social_root / sub).glob("*.md")))

    entries: list[dict] = []
    for f in files:
        meta, body = _read_frontmatter_md(f)
        urls = meta.get("source_urls") or []
        if isinstance(urls, str):
            urls = [urls]
        urls = [u.strip() for u in urls if _is_url(u)]
        entries.append({"path": f, "meta": meta, "body": body, "urls": urls})

    # Thứ tự ưu tiên gán URL: file nhỏ/ít URL trước? Để ổn định: giữ thứ tự thư mục.
    taken: set[str] = set()
    assigned: dict[str, str] = {}
    for e in entries:
        for u in e["urls"]:
            if _norm_url_key(u) not in taken:
                assigned[str(e["path"])] = u
                taken.add(_norm_url_key(u))
                break

    # pass 2: URL bài đầu tiên trong thân bài (youtube watch, tiktok video, instagram /p/, threads /post/)
    _body_url_patterns = [
        re.compile(r"https://www\.youtube\.com/watch\?v=[\w-]{11}"),
        re.compile(r"https://www\.tiktok\.com/@[\w.]+/video/\d+"),
        re.compile(r"https://www\.instagram\.com/(?:p|reel)/[\w-]+/?"),
        re.compile(r"https://www\.threads\.com/@[\w.]+/post/[\w-]+"),
        re.compile(r"https://www\.facebook\.com/(?:reel|[\w.]+/posts)/[^\s)\]>\"']+"),
    ]
    for e in entries:
        key = str(e["path"])
        if key in assigned:
            continue
        for pat in _body_url_patterns:
            m = pat.search(e["body"])
            if m and _norm_url_key(m.group(0)) not in taken:
                assigned[key] = m.group(0)
                taken.add(_norm_url_key(m.group(0)))
                break

    # pass 3: fragment trên URL kênh đầu tiên
    for e in entries:
        key = str(e["path"])
        if key in assigned:
            continue
        base = e["urls"][0] if e["urls"] else f"https://uit.edu.vn/social/{slugify(e['path'].stem, 60)}"
        frag = f"{base.split('#')[0]}#{slugify(e['path'].stem, 60)}"
        assigned[key] = frag
        taken.add(_norm_url_key(frag))
        warnings.append(f"social {e['path'].name}: không còn URL riêng → dùng fragment {frag}")

    rows: list[dict] = []
    for i, e in enumerate(entries, 1):
        src: Path = e["path"]
        rel_sub = src.relative_to(social_root).as_posix()  # vd youtube/08a_....md
        # tên file trong raw/social: giữ nguyên tên (tránh trùng giữa các thư mục)
        fname = f"social/{rel_sub}"
        dest = raw_dir / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dest)
        url = assigned[str(src)]
        cat = (e["meta"].get("category") or "Mạng xã hội - Khác").strip()
        platform = rel_sub.split("/")[0] if "/" in rel_sub else "tong_hop"
        rows.append(
            {
                "file_name": fname,
                "source_url": url,
                "published_date": "",  # ngày đăng nằm trong từng block (parser tách)
                "category": cat,
                "source_kind": "social",
                "title": (e["meta"].get("title") or src.stem).strip(),
                "portal": "social",
                "source_dataset": "08_mang_xa_hoi_md",
                "platform": platform,
                "social_group": _social_group(rel_sub),
                "original_file": rel_sub,
            }
        )
    logger.info("Social staging: %d file .md → data/raw/social/", len(entries))
    return rows, warnings


def _social_group(rel_sub: str) -> str:
    """Phân nhóm chức năng file social: transcript / post / profile / index / notes."""
    name = os.path.basename(rel_sub).lower()
    if "transcript" in name and "_p" in name and "index" not in name:
        return "youtube_transcript"
    if name.startswith(("03a_", "03b_")) and "mo_ta" in name:
        return "youtube_description"
    if "facebook" in name and ("bai_dang" in name or name.startswith(("11_", "12_", "12b_", "12c_", "13_"))):
        return "facebook_posts_md"
    if "instagram" in name and "ho_so" in name:
        return "instagram_posts_md"
    if "threads" in name:
        return "threads_posts_md"
    if name.startswith("tiktok") or "tiktok_" in name:
        return "tiktok"
    if "comments" in name:
        return "youtube_comments"
    if "index" in name or "tong_hop" in name:
        return "index"
    if "ghi_chu" in name or "canh_bao" in name or "danh_muc" in name or "kenh_chinh_thuc" in name or "cac_nen_tang" in name:
        return "notes"
    return "other"


# --------------------------------------------------------------------------- manifest.csv


def write_manifest(raw_dir: Path, rows: list[dict]) -> Path:
    """Ghi ``data/raw/manifest.csv`` (cột bắt buộc đứng đầu) + cột mở rộng."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "manifest.csv"
    extra_cols = [
        "source_kind",
        "title",
        "portal",
        "source_dataset",
        "platform",
        "social_group",
        "original_file",
        "post_id",
        "has_text_manifest",
        "page_count",
    ]
    cols = MANIFEST_COLUMNS + extra_cols
    # sort ổn định theo (source_kind, file_name)
    rows_sorted = sorted(rows, key=lambda r: (str(r.get("source_kind", "")), str(r.get("file_name", "")), str(r.get("source_url", ""))))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows_sorted:
            out = {k: ("" if r.get(k) is None else r.get(k)) for k in cols}
            w.writerow(out)
    return path


def validate_manifest(raw_dir: Path) -> dict[str, Any]:
    """Pre-flight: kiểm tra manifest.csv + posts.jsonl (theo AGENTS.md §3). Trả về báo cáo dict."""
    report: dict[str, Any] = {"ok": True, "errors": [], "warnings": [], "stats": {}}
    path = raw_dir / "manifest.csv"
    if not path.exists():
        report["ok"] = False
        report["errors"].append("Thiếu data/raw/manifest.csv")
        return report
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        rows = list(reader)
    missing = [c for c in MANIFEST_COLUMNS if c not in cols]
    if missing:
        report["ok"] = False
        report["errors"].append(f"manifest.csv thiếu cột: {missing}")
    urls = [(r.get("source_url") or "").strip() for r in rows]
    empty_urls = sum(1 for u in urls if not u)
    seen: dict[str, int] = {}
    dup_urls: list[str] = []
    for u in urls:
        k = _norm_url_key(u)
        seen[k] = seen.get(k, 0) + 1
    dup_urls = [u for u, c in seen.items() if c > 1]
    if dup_urls:
        report["warnings"].append(f"manifest.csv: {len(dup_urls)} source_url trùng (vd {dup_urls[:3]})")
    # mọi file_name phải tồn tại
    missing_files = []
    for r in rows:
        fn = (r.get("file_name") or "").strip()
        if not fn or not (raw_dir / fn).exists():
            missing_files.append(fn)
    if missing_files:
        report["ok"] = False
        report["errors"].append(f"{len(missing_files)} file_name không tồn tại (vd {missing_files[:3]})")
    # posts.jsonl
    posts_path = raw_dir / "facebook" / "posts.jsonl"
    post_count = 0
    bad_posts = 0
    dup_posts = 0
    if posts_path.exists():
        seen_pids: set[str] = set()
        seen_purls: set[str] = set()
        with posts_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    bad_posts += 1
                    continue
                post_count += 1
                for k in ("url", "date", "text", "author"):
                    if k not in obj:
                        bad_posts += 1
                        report["errors"].append(f"posts.jsonl thiếu trường {k}: {line[:80]}")
                        break
                pid = str(obj.get("post_id") or "")
                if pid and pid in seen_pids:
                    dup_posts += 1
                if pid:
                    seen_pids.add(pid)
                uk = _norm_url_key(obj.get("url") or "")
                if uk and uk in seen_purls:
                    dup_posts += 1
                if uk:
                    seen_purls.add(uk)
    else:
        report["warnings"].append("Không có data/raw/facebook/posts.jsonl")
    if bad_posts:
        report["ok"] = False
    if dup_posts:
        report["ok"] = False
        report["errors"].append(f"posts.jsonl có {dup_posts} bản ghi trùng post_id/url")
    report["stats"] = {
        "manifest_rows": len(rows),
        "manifest_unique_urls": len(seen),
        "empty_urls": empty_urls,
        "missing_files": len(missing_files),
        "facebook_posts": post_count,
    }
    return report


# --------------------------------------------------------------------------- main


def stage_all(source_dir: Path | None = None, raw_dir: Path | None = None) -> dict[str, Any]:
    """Dàn dựng toàn bộ ``data/raw/``. Idempotent. Trả về thống kê."""
    source_dir = Path(source_dir or SOURCE_DATA_DIR)
    raw_dir = Path(raw_dir or RAW_DIR)
    if not source_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy SOURCE_DATA_DIR={source_dir}. Đặt biến môi trường SOURCE_DATA_DIR trong .env"
        )
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1) PDF (copy) – cần map url→relpath cho bước web
    pdf_rows, pdf_url_to_rel = stage_pdfs(source_dir, raw_dir)
    # 2) social md trước (để biết URL mà curated/web không được chiếm)
    soc_rows, soc_warnings = stage_social(source_dir, raw_dir)
    social_urls = {r["source_url"] for r in soc_rows}
    # 3) web (06/07 + curated 00–05) – tránh mọi URL đã thuộc pdf/social
    web_rows, web_warnings = stage_web(
        source_dir, raw_dir, pdf_url_to_rel, social_reserved=social_urls
    )
    # 4) facebook
    fb_rows, fb_warnings = stage_facebook(source_dir, raw_dir)

    all_rows = pdf_rows + web_rows + fb_rows + soc_rows
    manifest_path = write_manifest(raw_dir, all_rows)

    warnings = web_warnings + fb_warnings + soc_warnings
    for w in warnings:
        logger.warning(w)

    report = validate_manifest(raw_dir)
    stats = {
        "manifest": str(manifest_path),
        "rows": {
            "pdf": len(pdf_rows),
            "web": len(web_rows),
            "facebook": len(fb_rows),
            "social": len(soc_rows),
            "total": len(all_rows),
        },
        "warnings": len(warnings),
        "preflight": report,
    }
    logger.info(
        "stage_raw xong: %s | pdf=%d web=%d facebook=%d social=%d | preflight ok=%s",
        manifest_path, len(pdf_rows), len(web_rows), len(fb_rows), len(soc_rows), report["ok"],
    )
    if not report["ok"]:
        logger.error("Pre-flight FAIL: %s", report["errors"])
    return stats


def main() -> int:
    from data_pipeline.parsers.normalize import to_nfc  # noqa: F401  (đảm bảo import được)

    logging.basicConfig(
        level=getattr(logging, config.get_log_level(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    stats = stage_all()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if stats["preflight"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
