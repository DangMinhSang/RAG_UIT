"""Bước 2 – Chạy toàn bộ parser: PDF → Web → Social → Facebook, rồi gộp manifest interim.

Thứ tự:
1. Nếu ``data/raw/manifest.csv`` chưa có → chạy ``data_pipeline.stage_raw`` (dựng raw từ
   dữ liệu đã thu thập ở ``SOURCE_DATA_DIR``; chỉ đọc nguồn, không sửa).
2. Chạy lần lượt ``parse_pdf.run()``, ``parse_web.run()``, ``parse_social.run()``,
   ``parse_facebook.run()`` (mỗi parser idempotent, ghi fragment manifest riêng).
3. Gộp các fragment → ``data/interim/manifest_interim.jsonl``.
4. Kiểm tra: đếm ký tự NFD còn sót trong text interim, tổng kết thành công/thất bại.

Chạy: ``python -m data_pipeline.parsers.run_all [--skip-pdf] [--pdf-workers N] [--no-ocr]``
Exit code 0 nếu mọi parser không có file lỗi (``failed == 0``); ngược lại 1.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from shared import config
from shared.config import INTERIM_DIR, RAW_DIR
from data_pipeline.parsers import interim_io as iio
from data_pipeline.parsers import normalize as nz

logger = logging.getLogger("data_pipeline.parsers.run_all")


def _count_nfd_in_interim(interim_dir: Path) -> tuple[int, int]:
    """Kiểm tra nhanh toàn bộ file trong ``manifest_interim.jsonl``: (số doc NFD, tổng số doc)."""
    nfd = 0
    total = 0
    for e in _iter_merged(interim_dir):
        rel = e.get("interim_file") or ""
        p = interim_dir / rel
        if not p.exists():
            continue
        total += 1
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            nfd += 1
            continue
        bad = not nz.is_nfc(payload.get("title") or "")
        for s in payload.get("sections", []):
            t = s.get("text") or ""
            if not nz.is_nfc(t) or not nz.is_nfc(s.get("title") or ""):
                bad = True
                break
        if bad:
            nfd += 1
    return nfd, total


def _fix_nfd_interim(interim_dir: Path) -> int:
    """Sửa các file interim còn NFD (vd từ lần chạy trước khi có chuẩn hoá ở write_interim_doc)."""
    fixed = 0
    for e in _iter_merged(interim_dir):
        p = interim_dir / (e.get("interim_file") or "")
        if not p.exists():
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        bad = not nz.is_nfc(payload.get("title") or "") or any(
            (not nz.is_nfc(s.get("text") or "")) or (not nz.is_nfc(s.get("title") or "")) or (not nz.is_nfc(s.get("author") or ""))
            for s in payload.get("sections", [])
        )
        if bad:
            iio.write_interim_doc(e["interim_file"], payload, interim_dir)
            fixed += 1
    return fixed


def _iter_merged(interim_dir: Path):
    p = interim_dir / "manifest_interim.jsonl"
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def run(
    *,
    raw_dir: Path | None = None,
    interim_dir: Path | None = None,
    skip_pdf: bool = False,
    no_ocr: bool = False,
    pdf_workers: int | None = None,
    pdf_limit: int | None = None,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir or RAW_DIR)
    interim_dir = Path(interim_dir or INTERIM_DIR)
    interim_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary: dict[str, Any] = {"stage_raw": None, "parsers": {}, "failed_total": 0}

    # 1) staging raw (chỉ khi chưa có manifest)
    if not (raw_dir / "manifest.csv").exists():
        logger.info("data/raw/manifest.csv chưa có → chạy stage_raw")
        from data_pipeline import stage_raw  # local import: chỉ cần khi thiếu raw

        try:
            rc = stage_raw.main()
        except Exception as exc:  # noqa: BLE001
            logger.exception("stage_raw lỗi: %s", exc)
            rc = 1
        summary["stage_raw"] = {"exit": rc}
    else:
        logger.info("data/raw/manifest.csv đã có → bỏ qua stage_raw (không sửa data/raw)")

    # 2) parsers
    from data_pipeline.parsers import parse_facebook, parse_pdf, parse_social, parse_web

    jobs: list[tuple[str, callable]] = []
    if not skip_pdf:
        jobs.append(
            (
                "pdf",
                lambda: parse_pdf.run(
                    raw_dir=raw_dir,
                    interim_dir=interim_dir,
                    limit=pdf_limit,
                    workers=pdf_workers,
                    ocr_enabled=(False if no_ocr else None),
                ),
            )
        )
    jobs.append(("web", lambda: parse_web.run(raw_dir=raw_dir, interim_dir=interim_dir)))
    jobs.append(("social", lambda: parse_social.run(raw_dir=raw_dir, interim_dir=interim_dir)))
    jobs.append(("facebook", lambda: parse_facebook.run(raw_dir=raw_dir, interim_dir=interim_dir)))

    for name, fn in jobs:
        t1 = time.time()
        logger.info("=== bắt đầu parser: %s ===", name)
        try:
            stats = fn()
        except Exception as exc:  # noqa: BLE001
            logger.exception("parser %s lỗi nghiêm trọng: %s", name, exc)
            stats = {"failed": 1, "errors": [{"file": "-", "error": f"{type(exc).__name__}: {exc}"}]}
        stats.pop("errors", None)
        stats.pop("skipped_files", None)
        stats["elapsed_seconds"] = round(time.time() - t1, 1)
        summary["parsers"][name] = stats
        failed = int(stats.get("failed", 0) or 0)
        summary["failed_total"] += failed
        logger.info(
            "parser %s xong: ok=%s failed=%s skipped=%s (%.1fs)",
            name,
            stats.get("ok"),
            failed,
            stats.get("skip", stats.get("skipped_short", 0)),
            stats["elapsed_seconds"],
        )

    # 3) gộp manifest fragments
    merged_path, n_merged = iio.merge_manifest_fragments(interim_dir)
    summary["manifest_interim"] = {"path": str(merged_path), "entries": n_merged}
    logger.info("manifest_interim.jsonl: %d dòng", n_merged)

    # 3b) chuẩn hoá NFC lần cuối cho mọi file interim (idempotent)
    n_fixed = _fix_nfd_interim(interim_dir)
    if n_fixed:
        logger.info("đã chuẩn hoá NFC cho %d file interim", n_fixed)
    summary["nfc_fixed_files"] = n_fixed

    # 4) kiểm tra NFD + thống kê theo source_type
    nfd_docs, total_docs = _count_nfd_in_interim(interim_dir)
    summary["nfd_docs"] = nfd_docs
    summary["interim_docs"] = total_docs
    by_type: dict[str, int] = {}
    for e in _iter_merged(interim_dir):
        by_type[e.get("source_type", "?")] = by_type.get(e.get("source_type", "?"), 0) + 1
    summary["by_source_type"] = by_type
    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    summary["ok"] = summary["failed_total"] == 0 and nfd_docs == 0
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chạy toàn bộ parser Bước 2")
    ap.add_argument("--skip-pdf", action="store_true", help="bỏ qua parse_pdf (giữ interim pdf cũ)")
    ap.add_argument("--no-ocr", action="store_true", help="tắt OCR")
    ap.add_argument("--pdf-workers", type=int, default=None)
    ap.add_argument("--pdf-limit", type=int, default=None)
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

    summary = run(
        skip_pdf=args.skip_pdf,
        no_ocr=args.no_ocr,
        pdf_workers=args.pdf_workers,
        pdf_limit=args.pdf_limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
