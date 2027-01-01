"""Local adapters for dense search, lexical search, and reranking."""

from collections.abc import Callable, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from shared.schema import Chunk, IndexNotReadyError


_FIELDS = ("ids", "documents", "metadatas")


def _chroma_error_types(errors: Any, labels: Sequence[str] | None = None) -> tuple[type[BaseException], ...]:
    """Collect chromadb exception classes when the installed version exposes them."""
    if labels is None:
        labels = tuple(name for name in dir(errors) if not name.startswith("_"))
    return tuple(
        cls for label in labels
        if isinstance(cls := getattr(errors, label, None), type)
        and issubclass(cls, BaseException)
    )


def open_collection(path: Path, name: str):
    """Open an existing local collection without a default embedder."""
    if not path.is_dir():
        raise IndexNotReadyError(f"Chroma index directory does not exist: {path}")

    try:
        import chromadb
    except ImportError as exc:
        raise IndexNotReadyError(f"Vector store is not ready: {path}") from exc
    errors = getattr(chromadb, "errors", None)
    open_errors = (OSError, RuntimeError, ValueError) + _chroma_error_types(errors)
    try:
        client = chromadb.PersistentClient(path=str(path), settings=chromadb.Settings(anonymized_telemetry=False))
    except open_errors as exc:
        raise IndexNotReadyError(f"Vector store is not ready: {path}") from exc
    missing_errors = _chroma_error_types(errors, ("NotFoundError", "InvalidCollectionException"))
    try:
        return client.get_collection(name=name, embedding_function=None)
    except missing_errors as exc:
        raise IndexNotReadyError(f"Chroma collection does not exist: {name}") from exc


def _chunks(
    ids: Sequence[str], documents: Sequence[str | None] | None, metadatas: Sequence[dict | None]
) -> list[Chunk]:
    if documents is None:
        raise IndexNotReadyError("Chroma index has no document text")
    if not len(ids) == len(documents) == len(metadatas):
        raise ValueError("Misaligned Chroma IDs, documents, and metadata")
    result = []
    for chunk_id, text, metadata in zip(ids, documents, metadatas):
        if not isinstance(text, str) or not text.strip():
            raise IndexNotReadyError(f"Chroma record {chunk_id!r} has no document text")
        metadata = dict(metadata or {})
        status = metadata.get("status")
        published_date = metadata.get("published_date")
        result.append(Chunk(chunk_id, text, status if isinstance(status, str) and status else "active",
                            published_date if isinstance(published_date, str) else None, metadata))
    return result


def load_chunks(collection: Any, *, batch_size: int = 1000) -> list[Chunk]:
    """Read a bounded snapshot of a finalized collection, in stable ID order."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    count = collection.count()
    if not count:
        raise IndexNotReadyError("Chroma collection is empty")

    snapshot = {}
    for offset in range(0, count, batch_size):
        size = min(batch_size, count - offset)
        page = collection.get(limit=size, offset=offset, include=list(_FIELDS[1:]))
        try:
            rows = _chunks(*(page[field] for field in _FIELDS))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Chroma snapshot mismatch: invalid page") from exc
        if len(rows) != size:
            raise RuntimeError("Chroma snapshot mismatch: unexpected page length")
        for chunk in rows:
            if chunk.chunk_id in snapshot:
                raise RuntimeError("Chroma snapshot mismatch: duplicate ID")
            snapshot[chunk.chunk_id] = chunk
    if collection.count() != count:
        raise RuntimeError("Chroma snapshot mismatch: collection count changed")
    return [snapshot[chunk_id] for chunk_id in sorted(snapshot)]


class ChromaDenseSearch:
    def __init__(self, collection: Any, embed_query: Callable[[str], Sequence[float]]):
        self._collection = collection
        self._embed_query = embed_query

    def search(self, query: str, limit: int) -> list[Chunk]:
        if limit <= 0:
            return []
        count = self._collection.count()
        if not count:
            raise IndexNotReadyError("Chroma collection is empty")
        result = self._collection.query(query_embeddings=[list(self._embed_query(query))],
                                        n_results=min(limit, count), include=list(_FIELDS[1:]))
        if any(len(result[field]) != 1 for field in _FIELDS):
            raise ValueError("Expected one result batch from Chroma")
        return _chunks(*(result[field][0] for field in _FIELDS))


class BM25Search:
    def __init__(self, chunks: Sequence[Chunk]):
        from app.query_normalization import tokenize

        self._chunks = tuple(chunks)
        tokens = [tokenize(chunk.text) for chunk in self._chunks]
        self._terms = [set(row) for row in tokens]
        self._ranker = None
        if any(tokens):
            from rank_bm25 import BM25Okapi

            self._ranker = BM25Okapi(tokens)

    def search(self, query: str, limit: int) -> list[Chunk]:
        if limit <= 0 or self._ranker is None:
            return []
        from app.query_normalization import tokenize

        tokens = tokenize(query)
        terms = set(tokens)
        matches = [index for index, row in enumerate(self._terms) if not terms.isdisjoint(row)]
        if not matches:
            return []
        scores = _checked_scores(self._ranker.get_scores(tokens), len(self._chunks))
        matches.sort(key=lambda index: (-scores[index], self._chunks[index].chunk_id))
        return [self._chunks[index] for index in matches[:limit]]


def _checked_scores(values: Sequence[float], expected: int) -> list[float]:
    scores = [float(value) for value in values]
    if len(scores) != expected or not all(isfinite(value) for value in scores):
        raise ValueError("Scores must be finite and match the input length")
    return scores


def _identity(value):
    return value


class BGEReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self._model_name = model_name
        self._model = None

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self._model_name, local_files_only=True)
            except Exception as exc:
                raise IndexNotReadyError(f"Could not load local reranker: {self._model_name}") from exc
        values = self._model.predict(list(pairs), apply_softmax=False, activation_fn=_identity)
        scores = [float(value) for value in values]
        if len(scores) != len(pairs):
            raise ValueError("reranker must return one score per candidate")
        # Keep positions aligned; the retriever discards only the invalid scores.
        return scores
