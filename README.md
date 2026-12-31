# RAG_UIT

RAG_UIT is a retrieval-augmented question answering project built on public information from the University of Information Technology (UIT). It is intended for regulations, procedures, forms, announcements, and other official documents published on UIT websites.

Retrieval is the implemented part of the project. Index construction, document chunking, the API, the UI, and answer generation are still empty placeholders. This repository does not include crawled data or a prepared Chroma index.

## What is implemented

- `app/retriever.py` coordinates hybrid search, candidate fusion, recency adjustment, and reranking.
- `app/query_normalization.py` normalizes queries and tokenizes documents.
- `app/uit_synonyms.json` stores the query-side acronym expansions.
- `app/retrieval_backends.py` provides the Chroma, BM25, and BGE reranker adapters.
- `shared/schema.py` defines the `Chunk` record and `IndexNotReadyError`.

The placeholder modules are `data_pipeline/build_index.py`, `data_pipeline/chunking.py`, `app/api.py`, `app/generator.py`, and `app/ui.py`.

## How retrieval works

1. The query is lowercased, converted to NFC, and normalized to single spaces. Whole-token acronyms listed in `uit_synonyms.json` are replaced with their full Vietnamese forms. Expansion applies only to the query, not to stored documents. Vietnamese diacritics and query punctuation are preserved.
2. Two searches run in parallel against the same index snapshot: Chroma returns up to 20 dense candidates, and BM25 returns up to 20 lexical candidates.
3. The two ranked lists are merged by `chunk_id` using Reciprocal Rank Fusion with `k = 60`. A chunk contributes at most once per branch, and a chunk missing from a branch receives no score from that branch.
4. Chunks with status `superseded` are excluded before reranking. If the query contains a time cue such as "mới nhất", "hiện tại", "năm nay", "học kỳ này", or a standalone year from 1900 through 2099, valid publication dates receive a small recency bonus. This bonus only affects selection of the 20 reranking candidates; the final order comes from the reranker. A publication date is not treated as an effective date.
5. The 20 candidates are scored in one batch by the local `BAAI/bge-reranker-v2-m3` model. The result contains at most 5 chunks whose raw logit is finite and strictly greater than `min_score`, ordered by descending `rerank_score`.

`min_score` defaults to `0.0`. It is an uncalibrated starting threshold, not a tuned cutoff for UIT queries. An empty query or a query with no qualifying chunks returns `[]`; a missing or unusable index raises `IndexNotReadyError`.

## Preparing an index

The retriever only reads a finished Chroma collection. Document extraction, embedding, and index creation must happen before constructing a `Retriever`. By default it opens the collection `uit_chunks` under `data/chroma`.

Each record must have a unique stable ID and a non-empty `document` field. Metadata is optional. When present, `status` should be a string, and `published_date` must use `YYYY-MM-DD` to receive a recency bonus. Other metadata such as `source_url` is preserved on `hit.chunk.metadata`.

`Retriever.from_chroma` expects a caller-supplied `embed_query` callable that produces a vector using the same embedding model and query preprocessing used to build the index. The retriever does not embed documents or manage the index itself. BM25 is built from the snapshot at initialization, so a collection should be replaced offline or atomically and a new `Retriever` created afterward rather than changing it in place while it is serving requests.

The reranker loads a local model only; it does not download weights. If the default model is not in the local cache, pass a local path through `reranker_model`.

## Example

```python
from app.retriever import Retriever
from shared.schema import IndexNotReadyError

# Replace this with a call to the embedding model used to build the index.
def embed_query(text: str) -> list[float]:
    raise NotImplementedError

try:
    retriever = Retriever.from_chroma(embed_query)
except IndexNotReadyError as exc:
    print(f"Retrieval is not available: {exc}")
else:
    hits = retriever.retrieve("Học phí năm nay là bao nhiêu?")
    for hit in hits:
        source = hit.chunk.metadata.get("source_url")
        print(hit.chunk.chunk_id, hit.rerank_score, source)
```

Each `RetrievalHit` exposes `chunk`, `rrf_score`, `recency_boost`, and `rerank_score`. Use the `path` and `collection_name` arguments of `Retriever.from_chroma` to point at a different index location or collection.

## Setup and tests

```sh
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The retrieval tests run offline with synthetic chunks and do not require Chroma, `rank-bm25`, the BGE model, or network access. Running actual retrieval requires the packages listed in `requirements.txt`, a compatible index, and the reranker model already available locally. The retrieval pipeline has not been verified against a real UIT index or with a real model inference run.
