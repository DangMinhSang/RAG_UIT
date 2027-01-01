"""Dual index builder: local/mock Chroma API and offline dense + BM25 pipeline.

Bước 4 – Build index kép: Dense Vector Store (ChromaDB / Qdrant local) + BM25 (rank_bm25).

Quy chuẩn: ``agents(MQ).md`` §4 Bước 4.

* **Dense** – đọc ``data/processed/chunks.jsonl``, embed bằng model trong ``EMBEDDING_MODEL``
  (mặc định ``BAAI/bge-m3``; có thể là đường dẫn local), batch ``BATCH_SIZE`` (16/32) với
  thanh tiến trình ``tqdm``, upsert vào collection ``uit_rag`` kèm đầy đủ metadata.
  **Incremental**: trước khi embed, lấy danh sách ``chunk_id`` đã có trong collection; chỉ
  embed/upsert các chunk **mới** (hoặc chunk có ``content_hash`` thay đổi); chunk cũ không bị
  đụng tới. Lần chạy thứ 2 (không có gì mới) **không load model**, log đúng dòng
  ``0 new chunks to embed``.
* **BM25** – tokenizer tiếng Việt tự viết (regex) **bảo toàn mã môn học** (``IT007``,
  ``CS116``, ``SE104``, ``MA006``...) và **số hiệu văn bản** (``123/QD-DHCNTT``,
  ``QĐ 123/QD``, ``238/2025/NĐ-CP``...): token dạng chữ+số và dạng số hiệu được giữ nguyên,
  không tách rời. Build ``BM25Okapi`` trên **toàn bộ** ``chunks.jsonl`` mỗi lần chạy (nhanh),
  lưu ``data/bm25_index.pkl`` = ``{"bm25": obj, "chunk_ids": [...], ...}``.
* Idempotent: chạy lại nhiều lần cho cùng kết quả; chunk bị xoá khỏi ``chunks.jsonl`` sẽ bị
  xoá khỏi dense store (stale) để 2 index luôn đồng bộ.

Cấu hình (``.env``): ``EMBEDDING_MODEL``, ``VECTOR_DB_TYPE`` (chroma|qdrant), ``BATCH_SIZE``,
``COLLECTION_NAME``, ``EMBEDDING_DEVICE``, ``EMBEDDING_DTYPE``, ``EMBEDDING_MAX_SEQ_LENGTH``.

Chạy: ``python -m data_pipeline.build_index [--no-dense] [--no-bm25] [--limit N] [--recreate]``

Load validated chunks and optionally build a local Chroma index.

Embeddings are always supplied by the caller; this module never loads an
embedding model and never accesses the network.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import re
import sys
import time
import uuid
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable as _Iterable, TypeAlias

from shared import config
from shared.config import BM25_INDEX_PATH, CHUNKS_PATH, VECTOR_STORE_DIR
from shared.schema import Chunk, resolve_chunk_status
from data_pipeline.parsers import normalize as nz

if TYPE_CHECKING:
    from data_pipeline.chunking import ChunkingConfig

logger = logging.getLogger("data_pipeline.build_index")

DEFAULT_INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "uit_chunks"
MOCK_CHUNKS_PATH = Path(__file__).resolve().parents[1] / "data" / "mock_chunks.jsonl"

_MetadataScalar: TypeAlias = str | bool | int | float
_JsonValue: TypeAlias = _MetadataScalar | None | list["_JsonValue"] | dict[str, "_JsonValue"]
_IndexMetadata: TypeAlias = dict[str, _MetadataScalar]
_IndexRecords: TypeAlias = tuple[list[str], list[str], list[_IndexMetadata]]
_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_DIGITS_RE = re.compile(r"\A[0-9]+\Z")
_MIN_YEAR = 1900
_MAX_YEAR = 2099
_MISSING_COLLECTION_ERRORS = ("NotFoundError", "InvalidCollectionException")


def _chunk_rows(chunks: Iterable[Chunk]) -> list[Chunk]:
    if isinstance(chunks, (str, bytes, Mapping)):
        raise ValueError("chunks must be a non-empty iterable of Chunk")
    try:
        return list(chunks)
    except TypeError as exc:
        raise ValueError("chunks must be a non-empty iterable of Chunk") from exc


def validate_chunks(chunks: Iterable[Chunk]) -> None:
    """Reject chunks that cannot be safely written to the index."""
    _validated_metadatas(_chunk_rows(chunks))


def _validated_metadatas(rows: Sequence[Chunk]) -> list[_IndexMetadata]:
    if not rows:
        raise ValueError("chunks must not be empty")

    seen_ids: set[str] = set()
    metadatas: list[_IndexMetadata] = []
    for index, chunk in enumerate(rows):
        if not isinstance(chunk, Chunk):
            raise ValueError(f"chunk {index}: expected Chunk, got {type(chunk).__name__}")
        chunk_id = chunk.chunk_id
        label = f"chunk {index} ({chunk_id!r})"

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{label}: chunk_id must be a non-empty string")
        if chunk_id in seen_ids:
            raise ValueError(f"{label}: duplicate chunk_id {chunk_id!r}")
        seen_ids.add(chunk_id)

        if not isinstance(chunk.text, str) or not chunk.text.strip():
            raise ValueError(f"{label}: text must not be blank")
        if chunk.published_date is not None:
            _validate_published_date(chunk.published_date, f"{label} published_date")
        metadatas.append(_to_chroma_metadata(chunk, label, index))
    return metadatas


def _validate_published_date(value: Any, label: str) -> None:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise ValueError(f"{label} must be an ISO date in YYYY-MM-DD form: {value!r}")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{label} must be an ISO date in YYYY-MM-DD form (invalid calendar date): {value!r}"
        ) from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{label} must be an ISO date in YYYY-MM-DD form: {value!r}")


def _validated_effective_year(value: object, label: str) -> int | None:
    if value is None:
        return None
    year = 0
    if isinstance(value, int) and not isinstance(value, bool):
        year = value
    elif isinstance(value, str) and _DIGITS_RE.match(value.strip()):
        digits = value.strip().lstrip("0")
        if len(digits) == 4:
            year = int(digits)
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        raise ValueError(
            f"{label}: effective_year must be an integer year 1900-2099; "
            f"received type {type(value).__name__}"
        )
    return year


def _json_metadata(value: object, label: str, containers: set[int]) -> _JsonValue:
    """Validate and convert metadata to JSON-compatible values recursively."""
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{label} must be finite: {value!r}")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if not isinstance(value, (Mapping, list, tuple, set, frozenset)):
        raise ValueError(f"{label}: unsupported metadata type {type(value).__name__}")

    identity = id(value)
    if identity in containers:
        raise ValueError(f"{label}: circular metadata")
    containers.add(identity)
    try:
        if isinstance(value, Mapping):
            result: dict[str, _JsonValue] = {}
            for key, item in value.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{label}: metadata keys must be non-empty strings: {key!r}")
                result[key] = _json_metadata(item, f"{label}.{key}", containers)
            return result
        items = [_json_metadata(item, f"{label}[{i}]", containers) for i, item in enumerate(value)]
        if isinstance(value, (set, frozenset)):
            items.sort(key=lambda item: (str(item), _serialize_metadata(item)))
        return items
    finally:
        containers.remove(identity)


def _serialize_metadata(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _to_chroma_metadata(chunk: Chunk, label: str, index: int) -> _IndexMetadata:
    source = chunk.metadata if chunk.metadata is not None else {}
    if not isinstance(source, Mapping):
        raise ValueError(f"{label}: metadata must be a mapping")

    status = resolve_chunk_status(chunk.status, source.get("status"), location=f"chunk {index}")

    metadata_date = source.get("published_date")
    if metadata_date is not None:
        _validate_published_date(metadata_date, f"{label} metadata published_date")
    year = _validated_effective_year(source.get("effective_year"), label)

    values = _json_metadata(source, f"{label} metadata", set())
    assert isinstance(values, dict)  # The source is a mapping.
    metadata: _IndexMetadata = {}
    for key, value in values.items():
        if value is not None:
            metadata[key] = _serialize_metadata(value) if isinstance(value, (dict, list)) else value
    if year is not None:
        metadata["effective_year"] = year
    metadata["status"] = status
    if chunk.published_date is not None:
        metadata["published_date"] = chunk.published_date
    return metadata


def to_index_records(chunks: Iterable[Chunk]) -> _IndexRecords:
    """Validate chunks and return Chroma-ready records in input order."""
    rows = _chunk_rows(chunks)
    metadatas = _validated_metadatas(rows)
    return [chunk.chunk_id for chunk in rows], [chunk.text for chunk in rows], metadatas


def load_index_chunks(
    path: Path = MOCK_CHUNKS_PATH, *, chunking_config: ChunkingConfig | None = None
) -> list[Chunk]:
    """Load validated chunks through the chunking module."""
    from data_pipeline import chunking

    rows = chunking.load_chunks(Path(path), config=chunking_config)
    _validated_metadatas(rows)
    return rows


def _validated_embeddings(vectors: Any, expected: int) -> list[list[float]]:
    if isinstance(vectors, (str, bytes, Mapping)):
        raise ValueError("embed_documents must return one vector per text")
    try:
        rows = list(vectors)
    except TypeError as exc:
        raise ValueError("embed_documents must return one vector per text") from exc
    if len(rows) != expected:
        raise ValueError(
            f"embed_documents returned {len(rows)} vectors for {expected} texts"
        )

    result: list[list[float]] = []
    dimension: int | None = None
    for index, row in enumerate(rows):
        if isinstance(row, (str, bytes, Mapping)):
            raise ValueError(f"Embedding {index} must be a sequence of numbers")
        try:
            values = list(row)
        except TypeError as exc:
            raise ValueError(f"Embedding {index} must be a sequence of numbers") from exc
        if not values:
            raise ValueError(f"Embedding {index} must not be empty")
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise ValueError("Embedding vectors must all have the same length")
        converted: list[float] = []
        for value in values:
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Embedding {index} contains a non-numeric value") from exc
            if not isfinite(number):
                raise ValueError(f"Embedding {index} contains a non-finite value")
            converted.append(number)
        result.append(converted)
    return result


def _is_missing_collection_error(exc: BaseException, chromadb: Any) -> bool:
    errors = getattr(chromadb, "errors", None)
    for label in _MISSING_COLLECTION_ERRORS:
        cls = getattr(errors, label, None)
        if isinstance(cls, type) and isinstance(exc, cls):
            return True
    return False


def build_index(
    chunks: Iterable[Chunk],
    embed_documents: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    *,
    path: Path = DEFAULT_INDEX_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 128,
) -> int:
    """Replace a Chroma collection with ``chunks`` and caller-supplied embeddings."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    ids, documents, metadatas = to_index_records(chunks)

    embeddings: list[list[float]] = []
    dimension: int | None = None
    for start in range(0, len(ids), batch_size):
        batch_texts = documents[start : start + batch_size]
        batch_vectors = _validated_embeddings(embed_documents(batch_texts), len(batch_texts))
        batch_dimension = len(batch_vectors[0])
        if dimension is None:
            dimension = batch_dimension
        elif batch_dimension != dimension:
            raise ValueError("Embedding vectors must all have the same length across batches")
        embeddings.extend(batch_vectors)

    import chromadb

    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(name=collection_name)
    except Exception as exc:
        if not _is_missing_collection_error(exc, chromadb):
            raise
    collection = client.create_collection(name=collection_name, embedding_function=None)

    total = 0
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        collection.add(
            ids=ids[start:stop],
            documents=documents[start:stop],
            embeddings=embeddings[start:stop],
            metadatas=metadatas[start:stop],
        )
        total += stop - start if stop <= len(ids) else len(ids) - start
    return total


build_chroma_index = build_index
prepare_index_records = to_index_records

# =========================================================================== offline pipeline
#: Các key metadata được đưa vào payload của dense store (scalar, đã flatten).
_SCALAR_META_KEYS = (
    "doc_id",
    "chunk_index",
    "chunk_total",
    "so_quyet_dinh",
    "chuong",
    "dieu",
    "khoan",
    "author",
    "platform",
    "video_id",
    "post_id",
    "portal",
    "source_file",
    "has_table",
    "token_count",
    "content_hash",
    "section_kind",
    "raw_kind",
    "social_group",
)


# =========================================================================== chunks loading


def load_chunks(path: Path | None = None) -> list[dict[str, Any]]:
    """Đọc ``chunks.jsonl`` → list dict (đã validate nhẹ bằng Pydantic Chunk)."""
    path = Path(path or CHUNKS_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path}. Chạy trước: python -m data_pipeline.chunking")
    out: list[dict[str, Any]] = []
    bad = 0
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                c = Chunk.model_validate(o)
            except Exception as exc:  # noqa: BLE001
                bad += 1
                if bad <= 5:
                    logger.error("chunk dòng %d không hợp lệ: %s", ln, str(exc)[:200])
                continue
            out.append(c.model_dump())
    if bad:
        logger.warning("bỏ %d dòng chunk không hợp lệ khi build index", bad)
    logger.info("đọc %d chunk từ %s", len(out), path)
    return out


# =========================================================================== metadata flatten


def flatten_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """Metadata phẳng (scalar) cho dense store: top-level fields + metadata dict."""
    md = dict(chunk.get("metadata") or {})
    status = resolve_chunk_status(
        chunk.get("status") if chunk.get("status") is not None else "active",
        md.get("status"),
        location="chunk metadata",
    )
    year = _validated_effective_year(md.get("effective_year"), "chunk metadata")
    if year is not None:
        md["effective_year"] = year
    md["status"] = status
    flat: dict[str, Any] = {
        "source_type": str(chunk.get("source_type") or ""),
        "source_url": str(chunk.get("source_url") or ""),
        "title": str(chunk.get("title") or ""),
        "published_date": str(chunk.get("published_date") or ""),
        "category": str(chunk.get("category") or ""),
        "chunk_id": str(chunk.get("chunk_id") or ""),
    }
    for k in _SCALAR_META_KEYS:
        if k in md and md[k] is not None:
            v = md[k]
            if isinstance(v, (bool, int, float, str)):
                flat[k] = v
            else:
                try:
                    flat[k] = json.dumps(v, ensure_ascii=False)
                except Exception:  # noqa: BLE001
                    pass
    # các key còn lại trong metadata (scalar) cũng giữ
    for k, v in md.items():
        if k in flat or v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            if isinstance(v, str) and len(v) > 2000:
                v = v[:2000]
            flat[k] = v
    # đảm bảo không có None / list / dict
    clean: dict[str, Any] = {}
    for k, v in flat.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            clean[str(k)] = v
        else:
            clean[str(k)] = json.dumps(v, ensure_ascii=False)[:2000]
    return clean


# =========================================================================== embedding model


def _resolve_device() -> str:
    dev = config.get_embedding_device()
    if dev in ("", "auto", "none"):
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"
    return dev


def _resolve_dtype(device: str) -> str:
    """Trả về 'float16' | 'float32'."""
    dt = config.get_embedding_dtype()
    if dt in ("", "auto"):
        return "float16" if device.startswith("cuda") else "float32"
    if dt in ("fp16", "half", "float16", "16"):
        return "float16" if device.startswith("cuda") else "float32"
    return "float32"


def load_embedder():
    """Load SentenceTransformer theo ``EMBEDDING_MODEL`` (local path hoặc HF id)."""
    import torch
    from sentence_transformers import SentenceTransformer

    model_name = config.get_embedding_model()
    device = _resolve_device()
    dtype = _resolve_dtype(device)
    t0 = time.time()
    kwargs: dict[str, Any] = {"device": device}
    if dtype == "float16":
        kwargs["model_kwargs"] = {"dtype": torch.float16}
    elif dtype == "float32":
        kwargs["model_kwargs"] = {"dtype": torch.float32}
    logger.info("load embedding model %r | device=%s dtype=%s", model_name, device, dtype)
    model = SentenceTransformer(model_name, **kwargs)
    max_seq = config.get_embedding_max_seq_length()
    try:
        model.max_seq_length = max_seq
    except Exception:  # noqa: BLE001
        pass
    logger.info(
        "model loaded in %.1fs | max_seq_length=%s | dim=%s",
        time.time() - t0,
        getattr(model, "max_seq_length", "?"),
        model.get_sentence_embedding_dimension(),
    )
    return model


def embed_texts(model, texts: list[str], batch_size: int) -> list[list[float]]:
    """Embed danh sách text → list vector (đã normalize, float32)."""
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [v.astype("float32").tolist() for v in vecs]


# =========================================================================== dense stores


class ChromaStore:
    kind = "chroma"

    def __init__(self, root: Path, collection: str):
        import chromadb

        self.path = root / "chroma"
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection_name = collection
        existing = [c.name for c in self.client.list_collections()]
        existed = collection in existing or any(getattr(c, "name", c) == collection for c in existing)
        self.col = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        self.existed = existed
        logger.info("chroma store: %s | collection=%s (mới=%s) | hiện có %d vector", self.path, collection, not existed, self.count())

    def count(self) -> int:
        return int(self.col.count())

    def existing(self) -> dict[str, str]:
        """``chunk_id → content_hash`` của mọi id đang có trong collection.

        Lấy theo từng trang (``limit``/``offset``) vì ``col.get()`` không giới hạn trên
        collection lớn (>~30k bản ghi) vượt giới hạn "too many SQL variables" của SQLite.
        """
        out: dict[str, str] = {}
        page = 5000
        offset = 0
        while True:
            res = self.col.get(include=["metadatas"], limit=page, offset=offset)
            ids = res.get("ids") or []
            metas = res.get("metadatas") or [None] * len(ids)
            for i, cid in enumerate(ids):
                m = metas[i] if i < len(metas) else None
                out[str(cid)] = str((m or {}).get("content_hash") or "")
            if len(ids) < page:
                break
            offset += page
        return out

    def delete(self, ids: list[str]) -> None:
        if ids:
            self.col.delete(ids=ids)

    def upsert(self, ids: list[str], embeddings: list[list[float]], documents: list[str], metadatas: list[dict[str, Any]]) -> None:
        self.col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:  # noqa: BLE001
            pass
        self.col = self.client.get_or_create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine"})


def _qdrant_point_id(chunk_id: str) -> str:
    """Qdrant chỉ nhận point id dạng số nguyên không dấu / UUID.

    ``chunk_id`` là hex 24 ký tự (sha1) → ánh xạ 1-1, ổn định sang UUID5; ``chunk_id``
    gốc vẫn được lưu trong payload (``chunk_id``) để tra cứu ngược.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"uit_rag:{chunk_id}"))


class QdrantStore:
    kind = "qdrant"

    def __init__(self, root: Path, collection: str, dim: int = 1024):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.path = root / "qdrant"
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path))
        self.collection_name = collection
        self.dim = dim
        self._dim_known = False
        self.existed = self.client.collection_exists(collection)
        if not self.existed:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        self._dim_known = True
        logger.info("qdrant store: %s | collection=%s (mới=%s) | hiện có %d vector", self.path, collection, not self.existed, self.count())

    def count(self) -> int:
        try:
            return int(self.client.count(self.collection_name, exact=True).count)
        except Exception:  # noqa: BLE001
            return 0

    def existing(self) -> dict[str, str]:
        out: dict[str, str] = {}
        next_off = None
        while True:
            pts, next_off = self.client.scroll(
                collection_name=self.collection_name,
                limit=512,
                offset=next_off,
                with_payload=True,
                with_vectors=False,
            )
            for p in pts:
                pl = p.payload or {}
                cid = str(pl.get("chunk_id") or p.id)
                out[cid] = str(pl.get("content_hash") or "")
            if next_off is None:
                break
        return out

    def delete(self, ids: list[str]) -> None:
        if ids:
            from qdrant_client.models import PointIdsList

            point_ids = [_qdrant_point_id(cid) for cid in ids]
            self.client.delete(collection_name=self.collection_name, points_selector=PointIdsList(points=point_ids))

    def upsert(self, ids: list[str], embeddings: list[list[float]], documents: list[str], metadatas: list[dict[str, Any]]) -> None:
        from qdrant_client.models import PointStruct

        points = []
        for i, cid in enumerate(ids):
            payload = dict(metadatas[i])
            payload["text"] = documents[i]
            payload["chunk_id"] = cid
            points.append(PointStruct(id=_qdrant_point_id(cid), vector=embeddings[i], payload=payload))
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)

    def reset(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        try:
            self.client.delete_collection(self.collection_name)
        except Exception:  # noqa: BLE001
            pass
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )


def _open_store(recreate: bool = False):
    """Mở dense store theo ``VECTOR_DB_TYPE`` (chroma default | qdrant)."""
    db = config.get_vector_db_type()
    collection = config.get_collection_name()
    root = Path(VECTOR_STORE_DIR)
    root.mkdir(parents=True, exist_ok=True)
    if db == "qdrant":
        store = QdrantStore(root, collection)
    elif db == "chroma":
        store = ChromaStore(root, collection)
    else:
        raise ValueError(f"VECTOR_DB_TYPE không hợp lệ: {db!r} (chỉ 'chroma' | 'qdrant')")
    if recreate and store.existed:
        logger.warning("--recreate: xoá collection %s cũ và tạo lại", collection)
        store.reset()
    return store


# =========================================================================== dense build


def build_dense(chunks: list[dict[str, Any]], *, batch_size: int | None = None, limit: int | None = None, recreate: bool = False) -> dict[str, Any]:
    batch_size = int(batch_size or config.get_batch_size())
    t0 = time.time()
    store = _open_store(recreate=recreate)
    chunks_use = chunks[:limit] if limit else chunks
    if limit:
        logger.info("--limit %d: chỉ build %d chunk đầu (không xoá stale)", limit, len(chunks_use))
        if store.count():
            logger.warning("--limit kết hợp collection đang có %d vector: kết quả so khớp chỉ mang tính thử nghiệm", store.count())

    # 1) incremental: so sánh chunk_id + content_hash với collection hiện có
    existing = store.existing()
    new_chunks: list[dict[str, Any]] = []
    changed_chunks: list[dict[str, Any]] = []
    current_ids: set[str] = set()
    for c in chunks_use:
        cid = str(c["chunk_id"])
        current_ids.add(cid)
        h = str((c.get("metadata") or {}).get("content_hash") or "")
        if cid not in existing:
            new_chunks.append(c)
        elif existing.get(cid) != h:
            changed_chunks.append(c)
    # stale: id có trong DB nhưng không còn trong chunks.jsonl hiện tại (chỉ khi không --limit)
    stale_ids = [] if limit else sorted(set(existing) - current_ids)

    todo = new_chunks + changed_chunks
    summary: dict[str, Any] = {
        "store": store.kind,
        "collection": store.collection_name,
        "chunks_in_jsonl": len(chunks_use),
        "existing_before": len(existing),
        "new_chunks": len(new_chunks),
        "changed_chunks": len(changed_chunks),
        "stale_deleted": 0,
        "unchanged_chunks": len(chunks_use) - len(todo),
        "embedded": 0,
        "count_after": len(existing),
        "batch_size": batch_size,
        "embedding_model": config.get_embedding_model(),
    }

    if stale_ids:
        # xoá theo lô để tránh payload quá lớn
        for i in range(0, len(stale_ids), 512):
            store.delete(stale_ids[i:i + 512])
        summary["stale_deleted"] = len(stale_ids)
        logger.info("xoá %d chunk stale (không còn trong chunks.jsonl) khỏi %s", len(stale_ids), store.kind)

    if not todo:
        msg = f"0 new chunks to embed ({len(chunks_use)} chunks already indexed, {len(changed_chunks)} changed)"
        logger.info(msg)
        print(msg)
        summary["count_after"] = store.count()
        summary["elapsed_seconds"] = round(time.time() - t0, 1)
        summary["message"] = msg
        return summary

    # 2) load model + embed theo batch với tqdm
    model = load_embedder()
    try:
        from tqdm import tqdm
    except Exception:  # pragma: no cover
        tqdm = None

    msg = f"{len(new_chunks)} new chunks to embed ({len(changed_chunks)} changed chunks to update)"
    logger.info(msg)
    print(msg)
    pbar = tqdm(total=len(todo), desc="embed+upsert", unit="chunk") if tqdm else None
    try:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            ids = [str(c["chunk_id"]) for c in batch]
            texts = [str(c["text"]) for c in batch]
            metas = [flatten_metadata(c) for c in batch]
            vecs = embed_texts(model, texts, batch_size=batch_size)
            store.upsert(ids=ids, embeddings=vecs, documents=texts, metadatas=metas)
            summary["embedded"] += len(batch)
            if pbar:
                pbar.update(len(batch))
    finally:
        if pbar:
            pbar.close()
        # giải phóng GPU
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    summary["count_after"] = store.count()
    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    logger.info(
        "dense xong: embedded=%d | collection=%s | count=%d | %.1fs",
        summary["embedded"],
        store.collection_name,
        summary["count_after"],
        summary["elapsed_seconds"],
    )
    return summary


# =========================================================================== BM25 tokenizer

#: Regex tokenizer tiếng Việt bảo toàn mã đặc thù UIT.
#:
#: Thứ tự ưu tiên (alternation):
#:   1. Số hiệu văn bản có tiền tố chữ: ``QĐ 123/QD``, ``QĐ 123/QĐ-ĐHCNTT``, ``NĐ 81/2021``
#:      → gộp thành 1 token ``"qd_123/qd"``? Không: giữ nguyên chuỗi (bỏ khoảng trắng giữa chữ
#:      và số) thành token ``qđ123/qd``?  Ta chuẩn hoá ``QĐ 123/QD`` → ``qd123/qd`` (gồm cả
#:      phần chữ + số hiệu) để không tách rời.
#:   2. Số hiệu văn bản dạng số: ``123/QD-DHCNTT``, ``238/2025/NĐ-CP``, ``81/2021/NĐ-CP``,
#:      ``790/QĐ-ĐHCNTT``, ``123/2026/QĐ-ĐHQG`` → giữ nguyên 1 token.
#:   3. Mã môn học / mã ngành: ``IT007``, ``CS116``, ``SE104``, ``MA006``, ``NT106``,
#:      ``7480201`` (mã ngành thuần số vẫn là 1 token số), ``IT007.L01``? → giữ ``it007``.
#:   4. Từ tiếng Việt (có dấu, gồm cả ``đ``): ``[A-Za-zÀ-ỹ...]`` gom cụm chữ cái.
#:   5. Số (có dấu phân cách nghìn/thập phân): ``1.234.567``, ``8.000.000``.
#:
#: Tất cả lowercase + NFC.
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

#: Ký tự ``đ``/``Đ`` nằm ngoài dải ``À-ỹ``? Không – ``đ`` (U+0111) nằm trong ``À-ỹ``
#: nhưng để chắc chắn ta thêm tường minh vào regex ở biên; test sẽ xác nhận.

_BM25_TOKENIZER_VERSION = "uit_vn_regex_v2"


def _norm_token(tok: str) -> str:
    t = nz.to_nfc(tok.lower()).strip()
    t = t.replace(" ", "").replace("đ", "đ").replace("ð", "đ")
    return t


def tokenize_vi(text: str) -> list[str]:
    """Tokenize văn bản tiếng Việt cho BM25, bảo toàn mã môn học & số hiệu văn bản.

    Ví dụ::

        >>> tokenize_vi("Xét học bổng môn IT007, CS116 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD")
        ['xét', 'học', 'bổng', 'môn', 'it007', 'cs116', 'theo', 'quyết', 'định', 'số',
         '123/qd-dhcntt', 'và', 'qd123/qd']
    """
    if not text:
        return []
    s = nz.to_nfc(text)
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


def build_bm25(chunks: list[dict[str, Any]], out_path: Path | None = None) -> dict[str, Any]:
    from rank_bm25 import BM25Okapi

    out_path = Path(out_path or BM25_INDEX_PATH)
    t0 = time.time()
    chunk_ids = [str(c["chunk_id"]) for c in chunks]
    corpus = [tokenize_vi(str(c.get("text") or "")) for c in chunks]
    n_empty = sum(1 for d in corpus if not d)
    bm25 = BM25Okapi(corpus) if corpus else None
    payload = {
        "bm25": bm25,
        "chunk_ids": chunk_ids,
        "tokenizer": _BM25_TOKENIZER_VERSION,
        "n_docs": len(chunk_ids),
        "avg_doc_len": round(sum(len(d) for d in corpus) / max(1, len(corpus)), 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    elapsed = round(time.time() - t0, 1)
    logger.info(
        "BM25 xong: %d docs | avg_len=%.1f | empty_docs=%d | %s | %.1fs",
        len(chunk_ids),
        payload["avg_doc_len"],
        n_empty,
        out_path,
        elapsed,
    )
    return {
        "path": str(out_path),
        "n_docs": len(chunk_ids),
        "avg_doc_len": payload["avg_doc_len"],
        "empty_docs": n_empty,
        "tokenizer": _BM25_TOKENIZER_VERSION,
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "elapsed_seconds": elapsed,
    }


# =========================================================================== orchestration


def run(
    chunks_path: Path | None = None,
    *,
    do_dense: bool = True,
    do_bm25: bool = True,
    limit: int | None = None,
    recreate: bool = False,
    batch_size: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    chunks = load_chunks(chunks_path)
    if not chunks:
        raise RuntimeError("chunks.jsonl rỗng – không có gì để index")
    summary: dict[str, Any] = {"n_chunks": len(chunks)}
    if do_dense:
        summary["dense"] = build_dense(chunks, batch_size=batch_size, limit=limit, recreate=recreate)
    if do_bm25:
        summary["bm25"] = build_bm25(chunks)
    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build dense vector store + BM25 index")
    ap.add_argument("--no-dense", action="store_true", help="bỏ qua dense store")
    ap.add_argument("--no-bm25", action="store_true", help="bỏ qua BM25")
    ap.add_argument("--limit", type=int, default=None, help="chỉ index N chunk đầu (test)")
    ap.add_argument("--recreate", action="store_true", help="xoá collection cũ, tạo lại từ đầu")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--test-tokenizer", action="store_true", help="chỉ in kết quả tokenize mẫu rồi thoát")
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

    if args.test_tokenizer:
        samples = [
            "Xét học bổng môn IT007, CS116, SE104, MA006 theo Quyết định số 123/QD-DHCNTT và QĐ 123/QD",
            "Nghị định 238/2025/NĐ-CP; Quyết định số 790/QĐ-ĐHCNTT ngày 28/9/2022",
            "Mã ngành 7480201 (Công nghệ Thông tin), học phí 8.000.000 đồng/học kỳ",
        ]
        for s in samples:
            print(s)
            print("  ->", tokenize_vi(s))
        return 0

    try:
        summary = run(
            do_dense=not args.no_dense,
            do_bm25=not args.no_bm25,
            limit=args.limit,
            recreate=args.recreate,
            batch_size=args.batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("build_index lỗi: %s", exc)
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
