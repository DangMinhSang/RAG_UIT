"""Bước 2 – Parse PDF: PDF text → Markdown (pymupdf4llm, giữ bảng), PDF scan/garbled → OCR Tesseract vie.

Quy tắc (AGENTS.md §4 Bước 2):
* PDF văn bản thường → ``pymupdf4llm.to_markdown`` (giữ bảng Markdown ``| col |``).
* PDF scan (tổng ký tự trích xuất < 50 ký tự/trang) → OCR Tesseract ``vie``.
* PDF có text layer nhưng bị lỗi font (garbled: tỉ lệ dấu tiếng Việt ~0, không phải tiếng Anh,
  phần lớn trang là ảnh) → OCR.
* Ghi danh sách file đã OCR vào ``data/interim/ocr_review.log``.
* Output: ``data/interim/pdfs/<stem>.json`` + fragment ``data/interim/_manifest_pdf.jsonl``.

Chạy: ``python -m data_pipeline.parsers.parse_pdf [--limit N] [--workers K] [--no-ocr]``
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from shared import config
from shared.config import INTERIM_DIR, OCR_REVIEW_LOG, RAW_DIR
from data_pipeline.parsers import interim_io as iio
from data_pipeline.parsers.normalize import normalize_text, to_nfc

logger = logging.getLogger("data_pipeline.parsers.parse_pdf")

#: Ký tự có dấu tiếng Việt (để nhận diện text layer bị lỗi font)
_VN_DIACRITIC_CHARS = set(
    "ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
    "ĂÂĐÊÔƠƯÀẢÃÁẠẰẲẴẮẶẦẨẪẤẬÈẺẼÉẸỀỂỄẾỆÌỈĨÍỊÒỎÕÓỌỒỔỖỐỘỜỞỠỚỢÙỦŨÚỤỪỬỮỨỰỲỶỸÝỴ"
)
_EN_STOPWORDS = {
    "the", "and", "of", "to", "in", "for", "is", "on", "with", "by", "this", "that",
    "are", "be", "as", "or", "from", "at", "an", "not", "will", "shall", "may",
}
_WORD_RE = re.compile(r"[A-Za-zÀ-ỹ]+")

#: Ngưỡng ký tự/trang tối thiểu (AGENTS.md: < 50 ký tự/trang → PDF scan)
MIN_CHARS_PER_PAGE = config.get_ocr_min_chars_per_page()  # đọc env, mặc định 50


# --------------------------------------------------------------------------- text analysis helpers


def _viet_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c in _VN_DIACRITIC_CHARS) / len(letters)


def _english_ratio(text: str) -> float:
    words = _WORD_RE.findall(text or "")
    if not words:
        return 0.0
    return sum(1 for w in words if w.isascii() and w.lower() in _EN_STOPWORDS) / len(words)


def classify_pdf(path: Path) -> dict[str, Any]:
    """Phân loại 1 PDF: ``text`` (dùng pymupdf4llm) hay ``ocr`` (Tesseract).

    Trả về dict: ``kind`` ('text'|'ocr'), ``reason``, ``page_count``, ``text_chars``,
    ``viet_ratio``, ``english_ratio``, ``image_pages``.
    """
    import fitz  # pymupdf

    info: dict[str, Any] = {
        "kind": "text",
        "reason": "",
        "page_count": 0,
        "text_chars": 0,
        "viet_ratio": 0.0,
        "english_ratio": 0.0,
        "image_pages": 0,
    }
    try:
        doc = fitz.open(str(path))
    except Exception as exc:  # PDF hỏng
        info["kind"] = "error"
        info["reason"] = f"không mở được PDF: {exc}"
        return info
    try:
        n = doc.page_count
        text_parts: list[str] = []
        img_pages = 0
        for pg in doc:
            try:
                text_parts.append(pg.get_text() or "")
                if pg.get_images():
                    img_pages += 1
            except Exception:
                text_parts.append("")
        text = "".join(text_parts)
    finally:
        doc.close()
    n_chars = len(text.strip())
    cpp = n_chars / max(1, n)
    vc = _viet_ratio(text)
    en = _english_ratio(text)
    info.update(
        page_count=n,
        text_chars=n_chars,
        viet_ratio=round(vc, 4),
        english_ratio=round(en, 4),
        image_pages=img_pages,
    )
    if n == 0:
        info["kind"] = "error"
        info["reason"] = "PDF 0 trang"
        return info
    if cpp < MIN_CHARS_PER_PAGE:
        info["kind"] = "ocr"
        info["reason"] = f"scan/no-text-layer: {cpp:.1f} ký tự/trang < {MIN_CHARS_PER_PAGE} (tổng {n_chars} ký tự / {n} trang)"
        return info
    # Garbled text layer: font lỗi → chữ không dấu / ký tự lạ, không phải tiếng Anh, phần lớn trang có ảnh
    if vc < 0.02 and en < 0.12 and img_pages >= max(1, n // 2) and n_chars > 200:
        info["kind"] = "ocr"
        info["reason"] = (
            f"text layer lỗi font (tỉ lệ dấu tiếng Việt {vc:.3f}, english {en:.3f}, "
            f"{img_pages}/{n} trang có ảnh)"
        )
        return info
    info["reason"] = "text layer hợp lệ"
    return info


# --------------------------------------------------------------------------- text extraction


def _extract_text_pdf(path: Path) -> str:
    """PDF text → Markdown bằng pymupdf4llm (giữ bảng)."""
    import pymupdf4llm

    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        # pymupdf4llm in cảnh báo ra stdout – chặn lại để log sạch
        sys.stdout = buf
        md = pymupdf4llm.to_markdown(str(path), show_progress=False)
    finally:
        sys.stdout = old_stdout
    if not md or not md.strip():
        # fallback: fitz text thuần
        import fitz

        doc = fitz.open(str(path))
        try:
            md = "\n\n".join(pg.get_text() for pg in doc)
        finally:
            doc.close()
    return md or ""


def _ocr_page(tess_cmd: str, tessdata: str, lang: str, psm: int, dpi: int, png_path: str) -> str:
    """OCR 1 ảnh trang bằng Tesseract (subprocess)."""
    cmd = [tess_cmd, png_path, "stdout", "-l", lang, "--psm", str(psm)]
    if tessdata:
        cmd += ["--tessdata-dir", tessdata]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=180)
    except subprocess.TimeoutExpired:
        return ""
    except Exception:
        return ""
    out = r.stdout.decode("utf-8", "replace")
    out = out.replace("\f", "\n")
    return out


def _ocr_pdf(path: Path, cfg: dict[str, Any]) -> tuple[str, int, int]:
    """OCR toàn bộ trang của PDF. Trả về ``(text, ocr_pages, failed_pages)``."""
    import fitz

    tess_cmd = cfg["tess_cmd"]
    tessdata = cfg["tessdata"]
    lang = cfg["lang"]
    psm = cfg["psm"]
    dpi = cfg["dpi"]
    doc = fitz.open(str(path))
    pages: list[str] = []
    failed = 0
    tmpdir = tempfile.mkdtemp(prefix="uitocr_")
    try:
        for i, pg in enumerate(doc):
            img = os.path.join(tmpdir, f"p{i:04d}.png")
            try:
                pix = pg.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
                pix.save(img)
            except Exception:
                failed += 1
                continue
            txt = _ocr_page(tess_cmd, tessdata, lang, psm, dpi, img)
            try:
                os.remove(img)
            except OSError:
                pass
            if not txt.strip():
                failed += 1
            pages.append(txt.strip())
    finally:
        doc.close()
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    return "\n\n".join(p for p in pages if p), len(pages), failed


def _clean_pdf_markdown(md: str) -> str:
    """Làm sạch nhẹ markdown PDF (bỏ trang trống thừa, số trang cô lập) rồi normalize."""
    t = to_nfc(md or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = t.split("\n")
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        # dòng chỉ có số trang (vd "2", "12") đứng riêng → bỏ nếu là số thuần <= 4 ký tự
        if re.fullmatch(r"\d{1,4}", s):
            # giữ nếu dòng trước/kết thúc bằng bảng? đơn giản: bỏ khi đứng cô lập
            prev = out[-1].strip() if out else ""
            if not prev.startswith("|"):
                continue
        out.append(ln)
    return normalize_text("\n".join(out))


def _derive_title(md: str, fallback: str) -> str:
    """Tiêu đề PDF: ưu tiên manifest; nếu rỗng → dòng heading/đầu tiên có nghĩa."""
    fb = (fallback or "").strip()
    if fb:
        return fb
    for ln in (md or "").split("\n")[:40]:
        s = ln.strip().strip("#").strip()
        s = re.sub(r"^\*+|\*+$", "", s).strip()
        if 8 <= len(s) <= 200 and re.search(r"[A-Za-zÀ-ỹ]", s) and not s.startswith("|"):
            return s
    return "(không tiêu đề)"


# --------------------------------------------------------------------------- worker (chạy trong process con)

_WORKER_CFG: dict[str, Any] = {}


def _init_worker(cfg: dict[str, Any]) -> None:
    global _WORKER_CFG
    _WORKER_CFG = cfg
    logging.basicConfig(
        level=getattr(logging, cfg.get("log_level", "INFO"), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def _process_one(task: dict[str, Any]) -> dict[str, Any]:
    """Xử lý 1 PDF trong worker: phân loại → extract/OCR → trả payload doc interim."""
    raw_path = Path(task["raw_path"])
    cfg = _WORKER_CFG
    t0 = time.time()
    res: dict[str, Any] = {
        "doc_id": task["doc_id"],
        "raw_file": task["raw_file"],
        "ok": False,
        "error": "",
        "kind": "",
        "ocr_pages": 0,
        "page_count": 0,
        "chars": 0,
        "reason": "",
        "elapsed": 0.0,
        "payload": None,
    }
    try:
        if not raw_path.exists():
            raise FileNotFoundError(f"không thấy file {raw_path}")
        cls = classify_pdf(raw_path)
        res.update(
            kind=cls["kind"],
            page_count=cls["page_count"],
            reason=cls["reason"],
        )
        if cls["kind"] == "error":
            raise RuntimeError(cls["reason"])
        if cls["kind"] == "ocr":
            if not cfg.get("ocr_enabled", True):
                raise RuntimeError("PDF cần OCR nhưng OCR_ENABLED=false: " + cls["reason"])
            if not cfg.get("tess_cmd"):
                raise RuntimeError("PDF cần OCR nhưng không tìm thấy tesseract (TESSERACT_CMD)")
            text, npages, failed = _ocr_pdf(raw_path, cfg)
            res["ocr_pages"] = npages
            res["failed_pages"] = failed
            if not text.strip():
                raise RuntimeError(f"OCR không ra chữ (0 ký tự) – {cls['reason']}")
            md = text
            pdf_kind = "ocr"
        else:
            md = _extract_text_pdf(raw_path)
            if not md.strip():
                # text layer hợp lệ nhưng pymupdf4llm rỗng → thử OCR nếu bật
                if cfg.get("ocr_enabled", True) and cfg.get("tess_cmd"):
                    text, npages, failed = _ocr_pdf(raw_path, cfg)
                    if text.strip():
                        md = text
                        res["ocr_pages"] = npages
                        res["kind"] = "ocr"
                        pdf_kind = "ocr"
                if not md.strip():
                    raise RuntimeError("pymupdf4llm trả về rỗng và OCR không khả dụng")
            else:
                pdf_kind = "text"
        text_clean = _clean_pdf_markdown(md)
        if not text_clean.strip():
            raise RuntimeError("Nội dung sau làm sạch rỗng")
        title = task.get("title") or _derive_title(text_clean, "")
        sec = {
            "section_id": "0",
            "kind": "document",
            "title": title,
            "date": task.get("published_date") or "",
            "url": task.get("source_url") or "",
            "author": "",
            "text": text_clean,
            "meta": {
                "pdf_kind": pdf_kind,
                "ocr_pages": res["ocr_pages"],
                "page_count": cls["page_count"],
            },
        }
        payload = {
            "doc_id": task["doc_id"],
            "source_type": "pdf",
            "source_url": task["source_url"],
            "title": title,
            "published_date": task.get("published_date") or "",
            "category": task.get("category") or "",
            "platform": "",
            "social_group": "",
            "meta": {
                "pdf_kind": pdf_kind,
                "ocr_pages": res["ocr_pages"],
                "page_count": cls["page_count"],
                "viet_ratio": cls["viet_ratio"],
                "english_ratio": cls["english_ratio"],
                "portal": task.get("portal") or "",
                "raw_file": task["raw_file"],
            },
            "sections": [sec],
        }
        res["payload"] = payload
        res["chars"] = len(text_clean)
        res["title"] = title
        res["ok"] = True
    except Exception as exc:  # noqa: BLE001 – ghi lỗi từng file, tiếp tục file khác
        res["error"] = f"{type(exc).__name__}: {exc}"
    res["elapsed"] = round(time.time() - t0, 2)
    return res


# --------------------------------------------------------------------------- main entry


def run(
    raw_dir: Path | None = None,
    interim_dir: Path | None = None,
    *,
    limit: int | None = None,
    workers: int | None = None,
    ocr_enabled: bool | None = None,
) -> dict[str, Any]:
    """Parse toàn bộ PDF trong ``data/raw/manifest.csv`` → interim. Trả về thống kê."""
    raw_dir = Path(raw_dir or RAW_DIR)
    interim_dir = Path(interim_dir or INTERIM_DIR)
    interim_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in iio.load_raw_manifest(raw_dir) if r.get("source_kind") == "pdf"]
    if limit:
        rows = rows[:limit]
    workers = workers or config.get_pdf_workers()
    ocr_enabled = config.get_ocr_enabled() if ocr_enabled is None else ocr_enabled
    cfg = {
        "tess_cmd": config.get_tesseract_cmd(),
        "tessdata": get_tessdata_prefix(),
        "lang": config.get_ocr_lang(),
        "psm": config.get_ocr_psm(),
        "dpi": config.get_ocr_dpi(),
        "ocr_enabled": ocr_enabled,
        "log_level": config.get_log_level(),
    }
    if ocr_enabled and not cfg["tess_cmd"]:
        logger.warning("Không tìm thấy tesseract – PDF scan sẽ được ghi nhận lỗi (không OCR)")
    logger.info(
        "parse_pdf: %d PDF | workers=%d | OCR=%s lang=%s dpi=%d | tesseract=%s",
        len(rows), workers, ocr_enabled, cfg["lang"], cfg["dpi"], cfg["tess_cmd"] or "(none)",
    )

    tasks: list[dict[str, Any]] = []
    for r in rows:
        raw_path = raw_dir / r["file_name"]
        tasks.append(
            {
                "raw_path": str(raw_path),
                "raw_file": r["file_name"],
                "doc_id": iio.doc_id_for_url(r["source_url"]),
                "source_url": r["source_url"],
                "title": (r.get("title") or "").strip(),
                "published_date": (r.get("published_date") or "").strip(),
                "category": (r.get("category") or "").strip(),
                "portal": (r.get("portal") or "").strip(),
                "stem": Path(r["file_name"]).stem,
            }
        )

    stats: dict[str, Any] = {
        "total": len(tasks),
        "ok": 0,
        "failed": 0,
        "text_pdf": 0,
        "ocr_pdf": 0,
        "ocr_pages": 0,
        "errors": [],
    }
    entries: list[dict[str, Any]] = []
    ocr_review_lines: list[str] = []
    t_start = time.time()

    use_parallel = workers > 1 and len(tasks) > 1
    try:
        from tqdm import tqdm

        pbar = tqdm(total=len(tasks), desc="parse_pdf", unit="pdf")
    except Exception:  # pragma: no cover
        tqdm = None
        pbar = None

    def _handle(res: dict[str, Any], row: dict[str, str]) -> None:
        if res["ok"] and res.get("payload"):
            stem = Path(row["file_name"]).stem
            rel = f"pdfs/{stem}.json"
            payload = res["payload"]
            iio.write_interim_doc(rel, payload, interim_dir)
            entries.append(
                iio.make_manifest_entry(
                    row,
                    source_url=payload["source_url"],
                    title=payload["title"],
                    published_date=payload.get("published_date", ""),
                    category=payload.get("category", ""),
                    interim_file=rel,
                    payload=payload,
                    is_ocr=(payload.get("meta", {}).get("pdf_kind") == "ocr"),
                )
            )
            stats["ok"] += 1
            if res["kind"] == "ocr":
                stats["ocr_pdf"] += 1
                stats["ocr_pages"] += res.get("ocr_pages", 0)
                ocr_review_lines.append(
                    f"{datetime.now().isoformat(timespec='seconds')} | {row['file_name']} | "
                    f"pages={res.get('ocr_pages', 0)} | chars={res.get('chars', 0)} | ocr | {res.get('reason', '')}"
                )
            else:
                stats["text_pdf"] += 1
        else:
            stats["failed"] += 1
            err = res.get("error") or "lỗi không xác định"
            stats["errors"].append({"file": row["file_name"], "error": err})
            logger.error("PDF lỗi: %s – %s", row["file_name"], err)

    if use_parallel:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg,)) as ex:
            futs = {ex.submit(_process_one, t): r for t, r in zip(tasks, rows)}
            for fut in as_completed(futs):
                row = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                _handle(res, row)
                if pbar:
                    pbar.update(1)
    else:
        _init_worker(cfg)
        for t, row in zip(tasks, rows):
            res = _process_one(t)
            _handle(res, row)
            if pbar:
                pbar.update(1)
    if pbar:
        pbar.close()

    # ghi fragment manifest + ocr_review.log
    frag = iio.write_manifest_fragment("pdf", entries, interim_dir)
    if ocr_review_lines:
        OCR_REVIEW_LOG.parent.mkdir(parents=True, exist_ok=True)
        with OCR_REVIEW_LOG.open("w", encoding="utf-8", newline="\n") as f:
            f.write("# OCR review log – các PDF đã chạy OCR (Tesseract " + cfg["lang"] + ")\n")
            f.write("# format: timestamp | raw_file | pages | chars | mode | reason\n")
            for ln in ocr_review_lines:
                f.write(ln + "\n")
        # log cũng nằm trong interim dir chỉ định (nếu khác mặc định)
        alt = interim_dir / "ocr_review.log"
        if alt.resolve() != OCR_REVIEW_LOG.resolve():
            alt.write_text(OCR_REVIEW_LOG.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        # vẫn tạo file (rỗng) để downstream biết đã chạy
        with (interim_dir / "ocr_review.log").open("w", encoding="utf-8", newline="\n") as f:
            f.write("# OCR review log – không có PDF nào cần OCR trong lần chạy này\n")

    stats["elapsed_seconds"] = round(time.time() - t_start, 1)
    stats["manifest_fragment"] = str(frag)
    stats["ocr_review_log"] = str(interim_dir / "ocr_review.log")
    return stats


def get_tessdata_prefix() -> str:
    """Thư mục tessdata (chứa vie.traineddata) – ưu tiên TESSDATA_PREFIX/env rồi cạnh tesseract."""
    p = config.get_tessdata_prefix()
    if p and Path(p).is_dir():
        return p
    cmd = config.get_tesseract_cmd()
    if cmd:
        cand = Path(cmd).resolve().parent / "tessdata"
        if cand.is_dir():
            return str(cand)
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parse PDF → interim (text + OCR)")
    ap.add_argument("--limit", type=int, default=None, help="chỉ xử lý N PDF đầu (để test)")
    ap.add_argument("--workers", type=int, default=None, help="số process song song")
    ap.add_argument("--no-ocr", action="store_true", help="tắt OCR (PDF scan sẽ báo lỗi)")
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
    stats = run(limit=args.limit, workers=args.workers, ocr_enabled=(False if args.no_ocr else None))
    printable = {k: v for k, v in stats.items() if k != "errors"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    if stats["errors"]:
        print(f"errors ({len(stats['errors'])}):")
        for e in stats["errors"][:30]:
            print("  -", e["file"], "|", e["error"][:200])
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
