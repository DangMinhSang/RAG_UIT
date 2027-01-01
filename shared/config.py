"""Central configuration for the UIT RAG retrieval layer and offline data pipeline.

LLM settings are read purely from the supplied mapping/environment by
``load_llm_config`` (never from ``.env``). The offline pipeline reads optional
overrides from ``.env`` / process environment once at import time and exposes
the effective values through ``get_*()`` helpers and ``describe()``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT: Path = ROOT_DIR
DATA_DIR = ROOT_DIR / "data"
DEFAULT_MOCK_CHUNKS_PATH = DATA_DIR / "mock_chunks.jsonl"
DEFAULT_INDEX_PATH = DATA_DIR / "chroma"
DEFAULT_COLLECTION = "uit_chunks"

# --------------------------------------------------------------------------- pipeline paths
def _load_dotenv_if_available(path: Path) -> None:
    """Populate missing process env vars from ``path`` when python-dotenv exists."""
    if not path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    try:
        load_dotenv(path, override=False)
    except Exception:
        return


_load_dotenv_if_available(PROJECT_ROOT / ".env")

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

DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
RECOMMENDED_LLM_MODELS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "AITeamVN/GRPO-VI-Qwen2-7B-RAG",
)
DEFAULT_TEMPERATURE = 0.0
RECOMMENDED_TEMPERATURES = (0.0, 0.1)
MAX_TEMPERATURE = 1.0
DEFAULT_TIMEOUT = 60.0

_CHAT_COMPLETIONS_SUFFIX = "/chat/completions"


def _validate_base_url(value: str | None) -> str | None:
    if value is None:
        return None
    if any(ch.isspace() for ch in value):
        raise ValueError(f"LLM_BASE_URL must not contain whitespace: {value!r}")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(
            "LLM_BASE_URL must be an absolute http(s) URL with a host, "
            f"got {value!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Validated LLM connection settings.

    ``base_url`` is ``None`` when no LLM endpoint is configured, meaning the
    LLM-backed generation step is unavailable.
    """

    base_url: str | None
    model: str
    api_key: str | None = field(default=None, repr=False)
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT

    def __post_init__(self) -> None:
        model = self.model.strip()
        if not model:
            raise ValueError("LLM_MODEL must not be empty")
        object.__setattr__(self, "model", model)

        base_url = self.base_url.strip() if self.base_url is not None else None
        object.__setattr__(self, "base_url", _validate_base_url(base_url or None))

        api_key = self.api_key.strip() if self.api_key is not None else None
        object.__setattr__(self, "api_key", api_key or None)

        if isinstance(self.temperature, bool) or not math.isfinite(self.temperature):
            raise ValueError(
                f"LLM_TEMPERATURE must be finite, got {self.temperature!r}"
            )
        if not 0.0 <= self.temperature <= MAX_TEMPERATURE:
            raise ValueError(
                "LLM_TEMPERATURE must be between 0.0 and "
                f"{MAX_TEMPERATURE} (recommended: 0.0 or 0.1), got {self.temperature!r}"
            )

        if isinstance(self.timeout, bool) or not math.isfinite(self.timeout):
            raise ValueError(f"LLM_TIMEOUT must be finite, got {self.timeout!r}")
        if self.timeout <= 0.0:
            raise ValueError(
                f"LLM_TIMEOUT must be greater than 0 seconds, got {self.timeout!r}"
            )

    @property
    def endpoint(self) -> str | None:
        """Chat-completions URL derived from ``base_url``."""
        if self.base_url is None:
            return None
        base = self.base_url.rstrip("/")
        if base.endswith(_CHAT_COMPLETIONS_SUFFIX):
            return base
        return f"{base}{_CHAT_COMPLETIONS_SUFFIX}"


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _parse_float(name: str, raw: str | None, default: float) -> float:
    cleaned = _clean(raw)
    if cleaned is None:
        return default
    try:
        return float(cleaned)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def load_llm_config(env: Mapping[str, str] | None = None) -> LLMConfig:
    """Build ``LLMConfig`` from environment variables.

    Reads ``LLM_BASE_URL``, ``LLM_MODEL``, ``LLM_API_KEY``,
    ``LLM_TEMPERATURE`` and ``LLM_TIMEOUT``. Uses ``os.environ`` when ``env``
    is omitted. Never reads or writes ``.env`` files.
    """
    source = os.environ if env is None else env

    base_url = _clean(source.get("LLM_BASE_URL"))
    model = _clean(source.get("LLM_MODEL")) or DEFAULT_LLM_MODEL
    api_key = _clean(source.get("LLM_API_KEY"))
    temperature = _parse_float(
        "LLM_TEMPERATURE", source.get("LLM_TEMPERATURE"), DEFAULT_TEMPERATURE
    )
    timeout = _parse_float("LLM_TIMEOUT", source.get("LLM_TIMEOUT"), DEFAULT_TIMEOUT)

    return LLMConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        temperature=temperature,
        timeout=timeout,
    )

# --------------------------------------------------------------------------- pipeline env helpers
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
