"""Read-only adapter over the offline indexing pipeline artifacts.

Opens the dense Chroma store (``data/vector_store/chroma``) and the BM25 pickle
(``data/bm25_index.pkl``) built by the offline pipeline and exposes them through
the existing :class:`app.retriever.Retriever` (RRF fusion, reranking, status
and year filters unchanged). Nothing here creates directories or writes files,
and optional heavy dependencies load lazily, never at import time.
"""

from __future__ import annotations

import os
import pickle
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from app.retrieval_backends import (
    BGEReranker,
    ChromaDenseSearch,
    load_chunks,
    open_collection,
)
from app.retriever import RERANKER_MODEL, Retriever
from shared import config
from shared.schema import Chunk, IndexNotReadyError

DEFAULT_VECTOR_DIR: Path = config.VECTOR_STORE_DIR / "chroma"
DEFAULT_BM25_PATH: Path = config.BM25_INDEX_PATH
BM25_TOKENIZER_VERSION = "uit_vn_regex_v2"

# --------------------------------------------------------------------------- BM25 tokenizer

#: Vietnamese regex tokenizer preserving UIT-specific codes. Copy of the
#: pipeline definition; keep both in sync while version stays uit_vn_regex_v2.
_BM25_TOKEN_RE = re.compile(
    r"""
    (?P<doc_prefixed>
        (?:Q[ĐD]|QD|Qð|N[ĐD]|ND|TT|TB|KH|H[ĐD]|HD|CV|NQ|TTr|BC|CT)\s*\.?\s*
        \d{1,5}(?:\s*/\s*\d{2,4})?(?:\s*/\s*[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\-]*)?
    )
    | (?P<doc_num>
        \d{1,5}(?:/\d{2,4})?(?:/[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\-]*)+
    )
    | (?P<course_code>
        [A-Za-z]{2,5}\d{2,5}[A-Za-z]?(?:\.[A-Za-z0-9]{1,4})?
    )
    | (?P<word>
        [A-Za-zÀ-ỹ]+
    )
    | (?P<num>
        \d+(?:[.,]\d+)*
    )
    """,
    re.VERBOSE | re.UNICODE | re.IGNORECASE,
)


def _to_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _norm_token(tok: str) -> str:
    t = _to_nfc(tok.lower()).strip()
    t = t.replace(" ", "").replace("đ", "đ").replace("ð", "đ")
    return t


def tokenize_vi(text: str) -> list[str]:
    """Tokenize Vietnamese text for BM25, preserving course codes and document numbers.

    Example::

        >>> tokenize_vi("Xét học bổng môn IT007, CS116 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD")
        ['xét', 'học', 'bổng', 'môn', 'it007', 'cs116', 'theo', 'quyết', 'định', 'số',
         '123/qd-dhcntt', 'và', 'qd123/qd']
    """
    if not text:
        return []
    s = _to_nfc(text)
    toks: list[str] = []
    for m in _BM25_TOKEN_RE.finditer(s):
        kind = m.lastgroup
        raw = m.group(0)
        t = _norm_token(raw)
        if not t:
            continue
        if kind == "doc_prefixed":
            # "QĐ 123/QD" → "qd123/qd" ; "QĐ 123/QĐ-ĐHCNTT" → "qd123/qđ-đhcntt"
            t = t.replace(".", "")
        toks.append(t)
    return toks


# --------------------------------------------------------------------------- BM25 payload

_PICKLE_ERRORS = (
    OSError,
    EOFError,
    pickle.UnpicklingError,
    AttributeError,
    ImportError,
    ModuleNotFoundError,
    ValueError,
    TypeError,
)


def _validate_bm25_payload(payload: Any, path: Path) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise IndexNotReadyError(
            f"BM25 index {path} payload must be a dict, got {type(payload).__name__}"
        )
    if "tokenizer" not in payload:
        raise IndexNotReadyError(f"BM25 index {path} payload is missing 'tokenizer'")
    if payload["tokenizer"] != BM25_TOKENIZER_VERSION:
        raise IndexNotReadyError(
            f"BM25 index {path} tokenizer must be {BM25_TOKENIZER_VERSION!r}, "
            f"got {payload['tokenizer']!r}"
        )
    if "chunk_ids" not in payload:
        raise IndexNotReadyError(f"BM25 index {path} payload is missing 'chunk_ids'")
    chunk_ids = payload["chunk_ids"]
    if (
        not isinstance(chunk_ids, (list, tuple))
        or not chunk_ids
        or not all(isinstance(cid, str) and cid.strip() for cid in chunk_ids)
        or len(set(chunk_ids)) != len(chunk_ids)
    ):
        raise IndexNotReadyError(
            f"BM25 index {path} 'chunk_ids' must be a non-empty list of unique non-empty strings"
        )
    if "n_docs" in payload:
        n_docs = payload["n_docs"]
        if isinstance(n_docs, bool) or not isinstance(n_docs, int) or n_docs != len(chunk_ids):
            raise IndexNotReadyError(
                f"BM25 index {path} n_docs={n_docs!r} does not match "
                f"len(chunk_ids)={len(chunk_ids)}"
            )
    bm25 = payload.get("bm25")
    if bm25 is None or not callable(getattr(bm25, "get_scores", None)):
        raise IndexNotReadyError(
            f"BM25 index {path} payload has no usable 'bm25' ranker with get_scores()"
        )
    return payload


def load_bm25_payload(path: Path = DEFAULT_BM25_PATH) -> dict[str, Any]:
    """Load and validate the local BM25 pickle artifact.

    The pickle is a trusted local build output of the offline pipeline (it holds
    a fitted ranker object), so unpickling it is required; never point this at
    untrusted files.
    """
    path = Path(path)
    if not path.is_file():
        raise IndexNotReadyError(f"BM25 index does not exist: {path}")
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except _PICKLE_ERRORS as exc:
        raise IndexNotReadyError(f"Could not load BM25 index {path}: {exc}") from exc
    return _validate_bm25_payload(payload, path)


class PipelineBM25Search:
    """Sparse search backed by the pipeline's prebuilt BM25 ranker."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        chunks_by_id: Mapping[str, Chunk],
        *,
        tokenizer: Callable[[str], list[str]] = tokenize_vi,
    ) -> None:
        self._bm25 = payload["bm25"]
        self._chunk_ids = tuple(payload["chunk_ids"])
        self._chunks = chunks_by_id
        self._tokenizer = tokenizer

    def search(self, query: str, limit: int) -> list[Chunk]:
        if limit <= 0:
            return []
        tokens = self._tokenizer(query)
        if not tokens:
            return []
        raw_scores = self._bm25.get_scores(tokens)
        scores = [float(score) for score in raw_scores]
        if len(scores) != len(self._chunk_ids) or not all(isfinite(score) for score in scores):
            raise ValueError("BM25 scores must be finite and match the indexed chunk count")
        scored = [
            (score, chunk_id)
            for score, chunk_id in zip(scores, self._chunk_ids)
            if score > 0
        ]
        if not scored:
            return []
        if any(chunk_id not in self._chunks for _, chunk_id in scored):
            raise IndexNotReadyError("BM25 index and vector store are out of sync")
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self._chunks[chunk_id] for _, chunk_id in scored[:limit]]


# --------------------------------------------------------------------------- embeddings

def resolve_embedding_model(explicit: str | None = None) -> str:
    """Pick the query embedding model: explicit, then UI env var, then pipeline config."""
    for value in (explicit, os.getenv("RAG_UIT_EMBEDDING_MODEL")):
        if isinstance(value, str) and value.strip():
            return value.strip()
    return config.get_embedding_model().strip()


def _resolve_dtype(device: str) -> str:
    dtype = config.get_embedding_dtype()
    if dtype in ("", "auto"):
        return "float16" if device.startswith("cuda") else "float32"
    if dtype in ("fp16", "half", "float16", "16"):
        return "float16" if device.startswith("cuda") else "float32"
    return "float32"


def build_embed_query(model_name: str | None = None) -> Callable[[str], list[float]]:
    """Load the local embedding model and return a query -> vector callable."""
    name = resolve_embedding_model(model_name)
    try:
        import torch
        from sentence_transformers import SentenceTransformer

        device = config.get_embedding_device()
        if device in ("", "auto", "none"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = _resolve_dtype(device)
        model = SentenceTransformer(
            name,
            device=device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"dtype": torch.float16 if dtype == "float16" else torch.float32},
        )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        raise IndexNotReadyError(f"Could not load local embedding model: {name}: {exc}") from exc
    try:
        model.max_seq_length = config.get_embedding_max_seq_length()
    except Exception:
        pass

    def embed(query: str) -> list[float]:
        result = model.encode(
            [query],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if result is None or len(result) == 0:
            raise ValueError("Embedding model returned no vectors")
        row = result[0]
        if hasattr(row, "astype"):
            row = row.astype("float32")
        values = [float(value) for value in row]
        if not values or not all(isfinite(value) for value in values):
            raise ValueError("Embedding model returned an empty or non-finite vector")
        return values

    return embed


# --------------------------------------------------------------------------- entry point

def open_pipeline_index(
    *,
    vector_dir: Path | str | None = None,
    collection_name: str | None = None,
    bm25_path: Path | str | None = None,
    embed_query: Callable[[str], Sequence[float]] | None = None,
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    min_score: float = 0.0,
) -> Retriever:
    """Open the pipeline's Chroma + BM25 artifacts read-only and wire a Retriever."""
    vector_path = Path(vector_dir) if vector_dir else DEFAULT_VECTOR_DIR
    bm25_file = Path(bm25_path) if bm25_path else DEFAULT_BM25_PATH
    name = collection_name or config.get_collection_name()
    collection = open_collection(vector_path, name)
    chunks_by_id = {chunk.chunk_id: chunk for chunk in load_chunks(collection)}
    payload = load_bm25_payload(bm25_file)
    sparse = PipelineBM25Search(payload, chunks_by_id)
    embed = embed_query if embed_query is not None else build_embed_query(embedding_model)
    dense = ChromaDenseSearch(collection, embed)
    reranker = BGEReranker(reranker_model or RERANKER_MODEL)
    return Retriever(dense, sparse, reranker, min_score=min_score)
