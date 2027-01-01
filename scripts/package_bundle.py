"""Đóng gói sản phẩm Phần A để bàn giao cho Người B.

Tạo ``deliverables/nguoi_b_bundle.zip`` gồm:

* ``data/vector_store/`` (ChromaDB persistent – collection ``uit_rag``)
* ``data/bm25_index.pkl``
* ``shared/schema.py`` và ``shared/config.py`` (schema dùng chung + helper đọc .env)
* ``shared/HANDOVER_TO_NGUOI_B.md`` (mô tả định dạng index & cách dùng)
* ``data/processed/chunks.jsonl`` (tuỳ chọn, ``--with-chunks``, nặng ~60–140 MB)

KHÔNG bao giờ đóng gói ``.env`` (chứa cấu hình máy cá nhân).

Chạy: ``python -X utf8 scripts/package_bundle.py [--with-chunks]``

Lưu ý: ChromaDB đang mở bởi tiến trình khác (vd build_index) thì file sqlite có thể đang
được ghi dở – chỉ đóng gói khi build_index đã kết thúc.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared import config  # noqa: E402

logger = logging.getLogger("scripts.package_bundle")

DELIVERABLES_DIR = ROOT / "deliverables"
BUNDLE_PATH = DELIVERABLES_DIR / "nguoi_b_bundle.zip"


def _iter_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file())


def collect_files(with_chunks: bool = False) -> list[tuple[Path, str]]:
    """Trả về ``[(đường_dẫn_trên_đĩa, tên_trong_zip), ...]``."""
    items: list[tuple[Path, str]] = []

    vs_dir = Path(config.VECTOR_STORE_DIR)
    if not vs_dir.exists():
        raise FileNotFoundError(f"Thiếu {vs_dir} – chạy build_index trước")
    # chỉ lấy thư mục con chứa store thực tế (chroma/ hoặc qdrant/) – bỏ file tạm/log
    subdirs = [d for d in vs_dir.iterdir() if d.is_dir() and d.name in ("chroma", "qdrant")]
    if not subdirs:
        raise FileNotFoundError(f"Không thấy chroma/ hay qdrant/ trong {vs_dir}")
    for d in subdirs:
        for f in _iter_files(d):
            rel = f.relative_to(ROOT).as_posix()
            items.append((f, rel))

    bm25 = Path(config.BM25_INDEX_PATH)
    if not bm25.exists():
        raise FileNotFoundError(f"Thiếu {bm25} – chạy build_index trước")
    items.append((bm25, bm25.relative_to(ROOT).as_posix()))

    for rel in (
        "shared/schema.py",
        "shared/config.py",
        "shared/__init__.py",
        "shared/HANDOVER_TO_NGUOI_B.md",
    ):
        f = ROOT / rel
        if f.exists():
            items.append((f, rel))
        else:
            logger.warning("không thấy %s – bỏ qua", rel)

    if with_chunks:
        chunks = Path(config.CHUNKS_PATH)
        if chunks.exists():
            items.append((chunks, chunks.relative_to(ROOT).as_posix()))
    return items


def build_bundle(zip_path: Path = BUNDLE_PATH, with_chunks: bool = False) -> dict:
    t0 = time.time()
    items = collect_files(with_chunks=with_chunks)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(zip_path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in items:
            zf.write(src, arc)
    tmp.replace(zip_path)

    # manifest tóm tắt kèm ngoài zip (không chứa bí mật)
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "zip": str(zip_path),
        "size_mb": round(zip_path.stat().st_size / 1e6, 2),
        "n_files": len(items),
        "with_chunks": bool(with_chunks),
        "vector_db_type": config.get_vector_db_type(),
        "collection": config.get_collection_name(),
        "embedding_model": config.get_embedding_model(),
        "bm25_path": Path(config.BM25_INDEX_PATH).name,
        "chunks_path": str(Path(config.CHUNKS_PATH).relative_to(ROOT)),
    }
    (DELIVERABLES_DIR / "nguoi_b_bundle.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "bundle xong: %s | %d file | %.1f MB | %.1fs",
        zip_path,
        len(items),
        meta["size_mb"],
        time.time() - t0,
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Đóng gói vector_store + bm25_index.pkl + shared/schema.py cho Người B")
    ap.add_argument("--with-chunks", action="store_true", help="kèm cả data/processed/chunks.jsonl")
    ap.add_argument("--out", default=str(BUNDLE_PATH), help="đường dẫn file zip")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", stream=sys.stdout)
    meta = build_bundle(Path(args.out), with_chunks=args.with_chunks)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
