"""Bước 2 – Parse Facebook: ``data/raw/facebook/posts.jsonl`` → interim (mỗi bài 1 doc).

Quy tắc (AGENTS.md §4 Bước 2):
* Regex loại bỏ emoji thừa, chuỗi hashtag rác (``#UIT``, ``#sinhvien``, ``#tuyensinh``...),
  chuỗi ``"Xem thêm"`` / ``"See more"`` → ``normalize.clean_facebook_text``.
* Không có bình luận trong ``posts.jsonl`` (chỉ bài đăng của page) → không cần lọc comment.
* Chuẩn hoá NFC + khoảng trắng; ngày về ISO ``YYYY-MM-DD``.
* Output: ``data/interim/facebook/<post_id>.json`` (1 section ``kind="post"``) và fragment
  ``data/interim/_manifest_facebook.jsonl`` (1 dòng / bài; ``interim_file`` trỏ tới file json).

Chạy: ``python -m data_pipeline.parsers.parse_facebook``
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from shared import config
from shared.config import INTERIM_DIR, RAW_DIR
from data_pipeline.parsers import interim_io as iio
from data_pipeline.parsers import normalize as nz

logger = logging.getLogger("data_pipeline.parsers.parse_facebook")

MIN_TEXT_CHARS = 12  # bài ngắn hơn (vd "🥺") bị bỏ


def load_posts(raw_dir: Path) -> list[dict[str, Any]]:
    """Đọc ``data/raw/facebook/posts.jsonl`` (bỏ dòng hỏng, log cảnh báo)."""
    p = Path(raw_dir) / "facebook" / "posts.jsonl"
    posts: list[dict[str, Any]] = []
    if not p.exists():
        logger.error("Không tìm thấy %s", p)
        return posts
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.error("posts.jsonl:%d JSON lỗi – bỏ qua: %s", i, exc)
                continue
            if not isinstance(obj, dict):
                continue
            for k in ("url", "date", "text", "author"):
                if k not in obj:
                    logger.warning("posts.jsonl:%d thiếu trường %s", i, k)
            posts.append(obj)
    return posts


def _first_line_title(text: str, fallback: str) -> str:
    for ln in (text or "").split("\n"):
        s = ln.strip().strip("|").strip()
        if s:
            return (s[:120]).strip()
    return fallback


def run(
    raw_dir: Path | None = None,
    interim_dir: Path | None = None,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir or RAW_DIR)
    interim_dir = Path(interim_dir or INTERIM_DIR)
    out_dir = interim_dir / "facebook"
    out_dir.mkdir(parents=True, exist_ok=True)
    posts = load_posts(raw_dir)
    if limit:
        posts = posts[:limit]
    logger.info("parse_facebook: %d bài từ posts.jsonl", len(posts))

    stats: dict[str, Any] = {"total": len(posts), "ok": 0, "skipped_short": 0, "failed": 0, "errors": []}
    entries: list[dict[str, Any]] = []
    for i, p in enumerate(posts):
        try:
            url = (p.get("url") or "").strip()
            raw_text = p.get("text") or ""
            author = (p.get("author") or "UIT Facebook").strip()
            date = nz.to_iso_date(p.get("date") or p.get("datetime_utc") or "")
            pid = str(p.get("post_id") or "").strip() or f"post_{i:05d}"
            if not url:
                raise ValueError("thiếu url")
            text = nz.clean_facebook_text(raw_text)
            if len(text) < MIN_TEXT_CHARS:
                stats["skipped_short"] += 1
                logger.info("bỏ bài quá ngắn (%d ký tự): %s", len(text), url)
                continue
            title = _first_line_title(text, "Bài đăng Facebook – " + author)
            sec = nz.make_section(
                text,
                section_id="0",
                kind="post",
                title=title,
                date=date,
                url=url,
                author=author,
                meta={"post_id": pid, "page_url": p.get("page_url") or "", "datetime_utc": p.get("datetime_utc") or ""},
            )
            payload = iio.make_doc(
                source_type="facebook",
                source_url=url,
                title=title,
                published_date=date,
                category="Mạng xã hội - Facebook",
                sections=[sec],
                meta={
                    "author": author,
                    "post_id": pid,
                    "page_url": p.get("page_url") or "",
                    "source": p.get("source") or "",
                },
            )
            safe_pid = "".join(ch for ch in pid if ch.isalnum() or ch in "-_")[:64] or f"post_{i:05d}"
            interim_rel = f"facebook/{safe_pid}.json"
            iio.write_interim_doc(interim_rel, payload, interim_dir)
            # manifest entry (coi mỗi bài là 1 "raw row" ảo; raw_file = facebook/posts.jsonl)
            row = {
                "file_name": "facebook/posts.jsonl",
                "source_url": url,
                "published_date": date,
                "category": "Mạng xã hội - Facebook",
                "source_kind": "facebook",
                "title": title,
                "portal": "facebook",
                "platform": "facebook",
                "social_group": "facebook_posts",
                "post_id": pid,
            }
            entries.append(
                iio.make_manifest_entry(
                    row,
                    source_url=url,
                    title=title,
                    published_date=date,
                    category="Mạng xã hội - Facebook",
                    interim_file=interim_rel,
                    payload=payload,
                )
            )
            stats["ok"] += 1
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            stats["errors"].append({"file": p.get("url", "?"), "error": f"{type(exc).__name__}: {exc}"})
            logger.error("FB bài lỗi: %s – %s", p.get("url", "?"), exc)

    frag = iio.write_manifest_fragment("facebook", entries, interim_dir)
    stats["manifest_fragment"] = str(frag)
    return stats


def main() -> int:
    logging.basicConfig(
        level=getattr(logging, config.get_log_level(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    stats = run()
    printable = {k: v for k, v in stats.items() if k != "errors"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    for e in stats["errors"][:20]:
        print("  ERROR:", e["file"], "|", e["error"][:200])
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
