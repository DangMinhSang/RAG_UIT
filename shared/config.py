"""Typed configuration for the UIT RAG retrieval and LLM layers."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_MOCK_CHUNKS_PATH = DATA_DIR / "mock_chunks.jsonl"
DEFAULT_INDEX_PATH = DATA_DIR / "chroma"
DEFAULT_COLLECTION = "uit_chunks"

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
