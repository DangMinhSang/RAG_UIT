"""Central configuration for the offline data pipeline (Phần A).

All values can be overridden through environment variables / ``.env`` at the
project root (see ``.env.example``).  No absolute path is hardcoded in the
code: every path is derived from ``PROJECT_ROOT`` (the directory containing
``data_pipeline/`` and ``shared/``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

#: Load .env from the project root (never override variables already exported).
load_dotenv(PROJECT_ROOT / ".env", override=False)

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"
VECTOR_STORE_DIR: Path = DATA_DIR / "vector_store"
CHUNKS_PATH: Path = PROCESSED_DIR / "chunks.jsonl"
BM25_INDEX_PATH: Path = DATA_DIR / "bm25_index.pkl"
OCR_REVIEW_LOG: Path = INTERIM_DIR / "ocr_review.log"

#: Step-1 output (collected data) – only read by ``data_pipeline.stage_raw``.
#: Default: sibling ``data_main/`` (merged corpus) if it exists, else ``data/``.
_DEFAULT_SOURCE_DATA_DIR = (
    PROJECT_ROOT.parent / "data_main"
    if (PROJECT_ROOT.parent / "data_main").is_dir()
    else PROJECT_ROOT.parent / "data"
)
SOURCE_DATA_DIR: Path = Path(
    os.getenv("SOURCE_DATA_DIR", str(_DEFAULT_SOURCE_DATA_DIR))
).expanduser()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


# --------------------------------------------------------------------------- index config
def get_embedding_model() -> str:
    """HF model id or local directory of the sentence-transformers model."""
    return os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3"


def get_vector_db_type() -> str:
    """``chroma`` (default) or ``qdrant``."""
    return os.getenv("VECTOR_DB_TYPE", "chroma").strip().lower()


def get_collection_name() -> str:
    return os.getenv("COLLECTION_NAME", "uit_rag").strip() or "uit_rag"


def get_batch_size() -> int:
    return max(1, _env_int("BATCH_SIZE", 32))


def get_embedding_max_seq_length() -> int:
    return max(64, _env_int("EMBEDDING_MAX_SEQ_LENGTH", 512))


def get_embedding_device() -> str:
    return os.getenv("EMBEDDING_DEVICE", "auto").strip().lower() or "auto"


def get_embedding_dtype() -> str:
    """``float16`` (default on CUDA), ``float32`` or ``auto``."""
    return os.getenv("EMBEDDING_DTYPE", "auto").strip().lower() or "auto"


# --------------------------------------------------------------------------- parsing / OCR config
def get_ocr_enabled() -> bool:
    return _env_bool("OCR_ENABLED", True)


def get_ocr_lang() -> str:
    return os.getenv("OCR_LANG", "vie").strip() or "vie"


def get_ocr_dpi() -> int:
    return max(72, _env_int("OCR_DPI", 200))


def get_ocr_psm() -> int:
    return _env_int("OCR_PSM", 3)


def get_ocr_min_chars_per_page() -> int:
    """PDFs with fewer extracted chars/page than this are treated as scanned."""
    return max(1, _env_int("OCR_MIN_CHARS_PER_PAGE", 50))


def get_ocr_workers() -> int:
    default = max(1, min(8, (os.cpu_count() or 4)))
    return max(1, _env_int("OCR_WORKERS", default))


def get_pdf_workers() -> int:
    default = max(1, min(8, (os.cpu_count() or 4)))
    return max(1, _env_int("PDF_WORKERS", default))


def get_tesseract_cmd() -> str:
    """Resolve the Tesseract executable.

    Order: ``TESSERACT_CMD`` env var → ``tesseract`` on PATH → common Windows
    install locations.  Returns an empty string when nothing is found.
    """
    import shutil

    env = os.getenv("TESSERACT_CMD", "").strip()
    if env and Path(env).exists():
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
        Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
        PROJECT_ROOT / "tools" / "tesseract" / "tesseract.exe",
        PROJECT_ROOT.parent / "tools" / "tess" / "tesseract.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return ""


def get_tessdata_prefix() -> str:
    """Directory that contains ``vie.traineddata`` (TESSDATA_PREFIX)."""
    env = os.getenv("TESSDATA_PREFIX", "").strip()
    if env:
        return env
    cmd = get_tesseract_cmd()
    if cmd:
        cand = Path(cmd).resolve().parent / "tessdata"
        if cand.is_dir():
            return str(cand)
    return ""


# --------------------------------------------------------------------------- chunking config
def get_chunk_min_tokens() -> int:
    return max(50, _env_int("CHUNK_MIN_TOKENS", 300))


def get_chunk_max_tokens() -> int:
    return max(100, _env_int("CHUNK_MAX_TOKENS", 600))


def get_chunk_overlap_tokens() -> int:
    return max(0, _env_int("CHUNK_OVERLAP_TOKENS", 64))


def get_fb_chunk_max_tokens() -> int:
    return max(100, _env_int("FB_CHUNK_MAX_TOKENS", 500))


def get_min_doc_chars() -> int:
    """Cleaned documents shorter than this are dropped (noise floor)."""
    return max(0, _env_int("MIN_DOC_CHARS", 80))


# --------------------------------------------------------------------------- misc
def get_log_level() -> str:
    return os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"


@lru_cache(maxsize=1)
def describe() -> dict:
    """Human-readable snapshot of the effective configuration (for logs)."""
    return {
        "PROJECT_ROOT": str(PROJECT_ROOT),
        "SOURCE_DATA_DIR": str(SOURCE_DATA_DIR),
        "RAW_DIR": str(RAW_DIR),
        "INTERIM_DIR": str(INTERIM_DIR),
        "PROCESSED_DIR": str(PROCESSED_DIR),
        "VECTOR_STORE_DIR": str(VECTOR_STORE_DIR),
        "EMBEDDING_MODEL": get_embedding_model(),
        "VECTOR_DB_TYPE": get_vector_db_type(),
        "COLLECTION_NAME": get_collection_name(),
        "BATCH_SIZE": get_batch_size(),
        "OCR_ENABLED": get_ocr_enabled(),
        "OCR_LANG": get_ocr_lang(),
        "OCR_DPI": get_ocr_dpi(),
        "OCR_WORKERS": get_ocr_workers(),
        "PDF_WORKERS": get_pdf_workers(),
        "TESSERACT_CMD": get_tesseract_cmd(),
        "TESSDATA_PREFIX": get_tessdata_prefix(),
        "CHUNK_MIN_TOKENS": get_chunk_min_tokens(),
        "CHUNK_MAX_TOKENS": get_chunk_max_tokens(),
    }
