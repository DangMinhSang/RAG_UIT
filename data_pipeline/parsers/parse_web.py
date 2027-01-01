"""Bước 2 – Parse Web: làm sạch nội dung web (đã bóc ở ``data/raw/web/*.json``) → interim.

* HTML còn sót → BeautifulSoup4 bỏ nav/footer/script/style/sidebar/breadcrumb, giữ heading/list/bảng.
* Chuẩn hoá NFC + khoảng trắng (``normalize.normalize_text``).
* Giữ nguyên bảng Markdown (``| ... |``).
* ``published_date`` đã chuẩn ISO từ staging; nếu rỗng thử bóc từ nội dung/tiêu đề.
* Output: ``data/interim/web/<stem>.json`` + fragment ``data/interim/_manifest_web.jsonl``.

Chạy: ``python -m data_pipeline.parsers.parse_web``
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from shared import config
from shared.config import INTERIM_DIR, RAW_DIR
from data_pipeline.parsers import interim_io as iio
from data_pipeline.parsers import normalize as nz

logger = logging.getLogger("data_pipeline.parsers.parse_web")

#: Số ký tự tối thiểu để coi là tài liệu có nội dung (dưới ngưỡng → log & bỏ)
MIN_DOC_CHARS = config.get_min_doc_chars()

#: thẻ HTML "thật" (bỏ qua ``<br>`` – nhiều file markdown curated dùng ``<br>`` trong ô bảng,
#: nếu coi là HTML sẽ bị BeautifulSoup dồn thành 1 dòng và làm hỏng bảng)
_HTML_TAG_RE = re.compile(
    r"<(?!br\b)(?:div|span|p|b|i|strong|em|table|tr|td|th|a|img|ul|ol|li|h[1-6])\b[^>]*>", re.I
)


def _looks_like_html(text: str) -> bool:
    return bool(text) and len(_HTML_TAG_RE.findall(text)) >= 2


def clean_web_content(content: str) -> str:
    """Làm sạch nội dung web (markdown hoặc HTML thô) → markdown chuẩn."""
    c = content or ""
    if _looks_like_html(c):
        c = nz.html_to_markdown(c)
    else:
        # markdown thuần có ``<br>`` trong ô bảng → thay bằng dấu phân cách trong ô (giữ 1 dòng bảng)
        c = re.sub(r"(?i)<br\s*/?>", " / ", c)
    # bỏ khối trích dẫn metadata kiểu "> Thu thập ngày ..." không áp dụng cho web chính thống
    t = nz.normalize_text(c)
    return t


def run(
    raw_dir: Path | None = None,
    interim_dir: Path | None = None,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir or RAW_DIR)
    interim_dir = Path(interim_dir or INTERIM_DIR)
    interim_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        r
        for r in iio.load_raw_manifest(raw_dir)
        if r.get("source_kind") == "web" and not iio.is_social_web_row(r)
    ]
    rows.sort(key=lambda r: r["file_name"])
    if limit:
        rows = rows[:limit]
    logger.info("parse_web: %d tài liệu web (không gồm social)", len(rows))

    stats: dict[str, Any] = {"total": len(rows), "ok": 0, "failed": 0, "skipped_short": 0, "errors": []}
    entries: list[dict[str, Any]] = []
    for row in rows:
        rel_raw = row["file_name"]
        src = raw_dir / rel_raw
        try:
            if not src.exists():
                raise FileNotFoundError(f"thiếu file {src}")
            obj = json.loads(src.read_text(encoding="utf-8"))
            content = clean_web_content(obj.get("content") or "")
            title = (row.get("title") or obj.get("title") or "").strip()
            if not title:
                title = "(không tiêu đề)"
            pub = (row.get("published_date") or obj.get("published_date") or "").strip()
            if not pub:
                pub = nz.extract_date_from_text(content[:600], allow_dmy=True)
            pub = nz.to_iso_date(pub)
            if len(content) < MIN_DOC_CHARS:
                stats["skipped_short"] += 1
                logger.warning("web quá ngắn (%d ký tự < %d): %s", len(content), MIN_DOC_CHARS, rel_raw)
                continue
            sec = nz.make_section(
                content,
                section_id="0",
                kind="document",
                title=title,
                date=pub,
                url=row["source_url"],
                author="",
                meta={"portal": row.get("portal") or "", "merged_from": obj.get("merged_from") or []},
            )
            payload = iio.make_doc(
                source_type="web",
                source_url=row["source_url"],
                title=title,
                published_date=pub,
                category=(row.get("category") or obj.get("category") or "").strip(),
                sections=[sec],
                meta={"portal": row.get("portal") or "", "raw_file": rel_raw},
            )
            stem = Path(rel_raw).stem
            interim_rel = f"web/{stem}.json"
            iio.write_interim_doc(interim_rel, payload, interim_dir)
            entries.append(
                iio.make_manifest_entry(
                    row,
                    source_url=row["source_url"],
                    title=title,
                    published_date=pub,
                    category=payload["category"],
                    interim_file=interim_rel,
                    payload=payload,
                )
            )
            stats["ok"] += 1
        except Exception as exc:  # noqa: BLE001
            stats["failed"] += 1
            stats["errors"].append({"file": rel_raw, "error": f"{type(exc).__name__}: {exc}"})
            logger.error("web lỗi: %s – %s", rel_raw, exc)

    frag = iio.write_manifest_fragment("web", entries, interim_dir)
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
