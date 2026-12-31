"""Hybrid retrieval over local UIT chunks; no network work at import time."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
import re
from typing import Protocol

from app.multi_year import RetrievalPlan, plan_retrieval
from app.query_normalization import QueryNormalizer
from shared.schema import Chunk

try:
    from shared.schema import chunk_effective_year, chunk_status
except ImportError:
    def chunk_status(chunk: Chunk) -> str:
        status = chunk.status
        if not isinstance(status, str) or not status.strip():
            status = chunk.metadata.get("status") if chunk.metadata else None
        status = status.strip().lower() if isinstance(status, str) else ""
        return "active" if status in ("", "current") else status

    def chunk_effective_year(chunk: Chunk) -> int | None:
        year = chunk.metadata.get("effective_year") if chunk.metadata else None
        if isinstance(year, bool):
            return None
        if isinstance(year, str) and year.strip().isdigit():
            year = int(year)
        if not isinstance(year, int):
            return None
        return year if 1900 <= year <= 2099 else None

SEARCH_LIMIT = 20
CANDIDATE_LIMIT = 20
RESULT_LIMIT = 5
PER_YEAR_LIMIT = 3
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


@dataclass(frozen=True, slots=True)
class YearRetrieval:
    year: int
    query: str
    hits: tuple[RetrievalHit, ...]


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


def _allowed_statuses(plan: RetrievalPlan) -> tuple[str, ...]:
    statuses = {status.strip().lower() for status in plan.statuses if isinstance(status, str)}
    statuses.discard("current")
    statuses.add("active")
    if plan.years or plan.is_comparison:
        statuses.update(("active", "archived"))
    else:
        statuses &= {"active"}
    statuses.discard("superseded")
    return tuple(sorted(statuses, key=lambda status: ({"active": 0, "archived": 1}.get(status, 2), status)))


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
        plan = plan_retrieval(query)
        if plan.years:
            if plan.subqueries:
                entries = self._retrieve_by_plan(
                    plan, per_year=PER_YEAR_LIMIT, require_effective_year=False, time_hint_query=query
                )
                hits: list[RetrievalHit] = []
                seen: set[str] = set()
                for entry in entries:
                    for hit in entry.hits:
                        key = hit.chunk.chunk_id
                        if key in seen:
                            continue
                        seen.add(key)
                        hits.append(hit)
                return hits
            return self._search(
                query,
                _allowed_statuses(plan),
                allowed_years=frozenset(plan.years),
                time_hint_query=query,
            )
        return self._search(query, _allowed_statuses(plan), time_hint_query=query)

    def retrieve_by_year(self, query: str, *, per_year: int = PER_YEAR_LIMIT) -> list[YearRetrieval]:
        if per_year <= 0:
            raise ValueError("per_year must be positive")
        query = self._normalize(query)
        if not query:
            return []
        plan = plan_retrieval(query)
        return self._retrieve_by_plan(
            plan, per_year=per_year, require_effective_year=True, time_hint_query=query
        )

    def _retrieve_by_plan(
        self,
        plan: RetrievalPlan,
        *,
        per_year: int,
        require_effective_year: bool,
        time_hint_query: str,
    ) -> list[YearRetrieval]:
        allowed = _allowed_statuses(plan)
        grouped: dict[int, list] = {}
        for subquery in plan.subqueries:
            grouped.setdefault(subquery.year, []).append(subquery)
        years = list(dict.fromkeys(plan.years))
        for year in grouped:
            if year not in years:
                years.append(year)

        results: list[YearRetrieval] = []
        for year in years:
            subqueries = grouped.get(year)
            if not subqueries:
                results.append(YearRetrieval(year, plan.query, ()))
                continue
            merged: dict[str, RetrievalHit] = {}
            query_text = plan.query
            for subquery in subqueries:
                normalized = self._normalize(subquery.query)
                query_text = normalized if len(subqueries) == 1 else plan.query
                for hit in self._search(
                    normalized,
                    allowed,
                    year=year,
                    require_effective_year=require_effective_year,
                    result_limit=per_year,
                    time_hint_query=time_hint_query,
                ):
                    key = hit.chunk.chunk_id
                    if key not in merged or hit.rerank_score > merged[key].rerank_score:
                        merged[key] = hit
            hits = sorted(merged.values(), key=lambda hit: -hit.rerank_score)[:per_year]
            results.append(YearRetrieval(year, query_text, tuple(hits)))
        return results

    def _search(
        self,
        query: str,
        allowed_statuses: Sequence[str],
        *,
        year: int | None = None,
        require_effective_year: bool = False,
        allowed_years: frozenset[int] | None = None,
        result_limit: int = RESULT_LIMIT,
        time_hint_query: str | None = None,
    ) -> list[RetrievalHit]:
        if not query or result_limit <= 0:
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
                if chunk_status(chunk) == "superseded":
                    superseded.add(key)
                if key in seen:
                    continue
                seen.add(key)
                chunks.setdefault(key, chunk)
                scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)

        allowed = {status.strip().lower() for status in allowed_statuses}
        allowed.discard("superseded")
        eligible: dict[str, Chunk] = {}
        for key, chunk in chunks.items():
            if key in superseded:
                continue
            status = chunk_status(chunk)
            if status == "superseded" or status not in allowed:
                continue
            if year is not None:
                effective_year = chunk_effective_year(chunk)
                if require_effective_year:
                    if effective_year != year:
                        continue
                elif effective_year is not None and effective_year != year:
                    continue
            elif allowed_years and (effective_year := chunk_effective_year(chunk)) is not None:
                if effective_year not in allowed_years:
                    continue
            eligible[key] = chunk

        hint = query if time_hint_query is None else time_hint_query
        today = self._today() if _TIME_HINT.search(hint) else None
        boosts = {
            key: _recency(chunk.published_date, today) if today is not None else 0.0
            for key, chunk in eligible.items()
        }
        candidates = sorted(boosts, key=lambda key: (-(scores[key] + boosts[key]), -scores[key], key))[
            :CANDIDATE_LIMIT
        ]
        if not candidates:
            return []

        logits = self._reranker.score([(query, eligible[key].text) for key in candidates])
        if len(logits) != len(candidates):
            raise ValueError("reranker must return one score per candidate")
        hits = [
            RetrievalHit(eligible[key], scores[key], boosts[key], score)
            for key, logit in zip(candidates, logits)
            if isfinite(score := float(logit)) and score > self._min_score
        ]
        return sorted(hits, key=lambda hit: -hit.rerank_score)[:result_limit]
