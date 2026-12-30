"""Hybrid retrieval over local UIT chunks; no network work at import time."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
import re
from typing import Protocol

from app.query_normalization import QueryNormalizer
from shared.schema import Chunk

SEARCH_LIMIT = 20
CANDIDATE_LIMIT = 20
RESULT_LIMIT = 5
RRF_K = 60
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma"
DEFAULT_COLLECTION = "uit_chunks"
_TIME_HINT = re.compile(r"\b(?:mới nhất|hiện tại|năm nay|học kỳ này|(?:19|20)[0-9]{2})\b")
_UIT_TIMEZONE = timezone(timedelta(hours=7))


class SearchBackend(Protocol):
    def search(self, query: str, limit: int) -> Sequence[Chunk]: ...


class Reranker(Protocol):
    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    chunk: Chunk
    rrf_score: float
    recency_boost: float
    rerank_score: float


def _recency(published_date: str | None, today: date) -> float:
    if not published_date:
        return 0.0
    try:
        published = date.fromisoformat(published_date)
    except ValueError:
        return 0.0
    if published.isoformat() != published_date or published > today:
        return 0.0
    return 0.0002 * 2 ** (-(today - published).days / 180)


class Retriever:
    """Normalize, search in parallel, fuse candidates and rerank one batch."""

    def __init__(
        self,
        dense: SearchBackend,
        sparse: SearchBackend,
        reranker: Reranker,
        *,
        normalizer: QueryNormalizer | None = None,
        min_score: float = 0.0,
        today: Callable[[], date] | None = None,
    ) -> None:
        if not isfinite(min_score):
            raise ValueError("min_score must be finite")
        self._dense = dense
        self._sparse = sparse
        self._reranker = reranker
        self._normalize = (normalizer if normalizer is not None else QueryNormalizer()).normalize
        self._min_score = min_score
        self._today = today if today is not None else lambda: datetime.now(_UIT_TIMEZONE).date()

    @classmethod
    def from_chroma(
        cls,
        embed_query: Callable[[str], Sequence[float]],
        *,
        path: Path = DEFAULT_INDEX_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        reranker_model: str = RERANKER_MODEL,
        min_score: float = 0.0,
    ) -> "Retriever":
        """Open a finalized Chroma index and build BM25 once for this instance."""
        from app.retrieval_backends import (
            BGEReranker,
            BM25Search,
            ChromaDenseSearch,
            load_chunks,
            open_collection,
        )

        collection = open_collection(path, collection_name)
        return cls(
            ChromaDenseSearch(collection, embed_query),
            BM25Search(load_chunks(collection)),
            BGEReranker(reranker_model),
            min_score=min_score,
        )

    def retrieve(self, query: str) -> list[RetrievalHit]:
        query = self._normalize(query)
        if not query:
            return []

        with ThreadPoolExecutor(max_workers=2) as executor:
            dense = executor.submit(self._dense.search, query, SEARCH_LIMIT)
            sparse = executor.submit(self._sparse.search, query, SEARCH_LIMIT)
            rankings = (dense.result(), sparse.result())

        chunks: dict[str, Chunk] = {}
        scores: dict[str, float] = {}
        superseded: set[str] = set()
        for ranking in rankings:
            seen: set[str] = set()
            for rank, chunk in enumerate(ranking[:SEARCH_LIMIT], start=1):
                key = chunk.chunk_id
                if chunk.status.strip().lower() == "superseded":
                    superseded.add(key)
                if key in seen:
                    continue
                seen.add(key)
                chunks.setdefault(key, chunk)
                scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)

        today = self._today() if _TIME_HINT.search(query) else None
        boosts = {
            key: _recency(chunk.published_date, today) if today is not None else 0.0
            for key, chunk in chunks.items() if key not in superseded
        }
        candidates = sorted(boosts, key=lambda key: (-(scores[key] + boosts[key]), -scores[key], key))[
            :CANDIDATE_LIMIT
        ]
        if not candidates:
            return []

        logits = self._reranker.score([(query, chunks[key].text) for key in candidates])
        if len(logits) != len(candidates):
            raise ValueError("reranker must return one score per candidate")
        hits = [
            RetrievalHit(chunks[key], scores[key], boosts[key], score)
            for key, logit in zip(candidates, logits)
            if isfinite(score := float(logit)) and score > self._min_score
        ]
        return sorted(hits, key=lambda hit: -hit.rerank_score)[:RESULT_LIMIT]
