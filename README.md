# RAG_UIT

RAG_UIT is a retrieval-augmented question answering project built on public information from the University of Information Technology (UIT). It covers regulations, procedures, forms, announcements, forum answers, and other reference material published by UIT and its community.

The implemented parts are offline chunking, index preparation, hybrid retrieval, authority-aware citation prompting, grounded answer validation, and retrieval evaluation. The FastAPI service and Streamlit UI are still placeholders. Crawled data and prepared Chroma indexes are not committed to this repository.

## Project layout

- `shared/schema.py` defines `Chunk`, authority levels, source statuses, and source/forum-author classification.
- `shared/config.py` defines typed LLM configuration loaded from environment variables.
- `data_pipeline/chunking.py` loads JSONL records and splits them into deterministic chunks.
- `data_pipeline/build_index.py` validates chunks and builds a Chroma collection from caller-supplied embeddings.
- `data/mock_chunks.jsonl` contains six small synthetic records for offline examples and tests.
- `app/query_normalization.py` normalizes queries and expands UIT acronyms.
- `app/retrieval_backends.py` provides Chroma dense search, BM25 sparse search, and the BGE reranker adapter.
- `app/retriever.py` combines dense and sparse search, fuses candidates, applies lifecycle and year filters, and reranks.
- `app/multi_year.py` detects years and comparison questions and builds per-year sub-queries.
- `app/prompting.py` defines the Vietnamese system prompt and renders the `<context>` blocks.
- `app/generator.py` builds prompts, validates citations, and normalizes model output.
- `app/eval.py` computes `Hit@K`, `MRR@K`, and `Abstention Rate`.
- `app/api.py` and `app/ui.py` are empty placeholders.

## Source authority and lifecycle

Every source is classified into one of five authority levels:

| Level | Meaning |
| --- | --- |
| `high` | Official UIT documents and regulations on `*.uit.edu.vn` (PDF, DAA, CTSV, student portals) |
| `medium_high` | Teacher or staff posts and comments on `forum.uit.edu.vn` |
| `medium` | Official UIT, faculty, or office Facebook announcements |
| `low` | Secondary websites, blogs, and reference guides |
| `community` | Student or unknown-role accounts on `forum.uit.edu.vn` |

Forum authors are classified from their display name:

- A 7–10 digit numeric name is treated as a student ID: role `sinh_vien`, authority `community`, and display name masked as `Sinh viên ({first 4 digits}****)`.
- A name containing letters is treated as a teacher or staff member: role `giang_vien_can_bo`, authority `medium_high`.
- The username `system` (case-insensitive) is untrusted and mapped to role `chua_ro`, authority `community`.
- Anything else falls back to role `chua_ro`, authority `community`, and display name `Thành viên` when empty.

A declared authority value cannot override a lower authority determined from a forum author or host. URL checks reject malformed URLs, userinfo, and non-HTTP schemes.

Chunk status is one of `active`, `archived`, or `superseded`. Legacy `current` maps to `active`. Normal questions retrieve only `active` chunks; year-specific and comparison questions also retrieve `archived` chunks. `superseded` chunks are never retrieved. `effective_year` is read only from metadata in the range 1900–2099 and is never inferred from `published_date`.

## Data pipeline

`data_pipeline/chunking.py` accepts flat or nested JSONL records, validates required fields, and produces deterministic chunks with stable IDs. Splitting uses a default size of 800 characters, overlap of 100, and minimum chunk length of 40.

`data_pipeline/build_index.py` validates chunk metadata and prepares records for Chroma. It validates embedding batch sizes, finite values, and vector dimensions. Embeddings are passed in by the caller; the module does not load an embedding model or access the network.

The mock dataset contains:

- an archived 2013 UIT PDF regulation (`high`, `effective_year: 2013`);
- an active 2026 UIT PDF regulation (`high`, `effective_year: 2026`);
- a Facebook announcement (`medium`);
- a forum teacher answer (`medium_high`);
- a forum student answer with an MSSV (`community`);
- a reference blog post (`low`).

## Retrieval

1. The query is lowercased, converted to NFC, and normalized to single spaces. Whole-token acronyms listed in `app/uit_synonyms.json` are expanded in the query only. Vietnamese diacritics and punctuation are preserved.
2. `plan_retrieval` detects standalone years and comparison cues. Normal questions search `active` chunks. Year or comparison questions search both `active` and `archived` chunks and are split into one sub-query per detected year.
3. Dense and sparse searches run in parallel, each returning up to 20 candidates. Results are merged by `chunk_id` with Reciprocal Rank Fusion (`k = 60`).
4. `superseded` chunks are excluded, and status/year filters are applied before reranking. When the query contains a time cue such as `mới nhất`, `hiện tại`, `năm nay`, `học kỳ này`, or a year, valid publication dates receive a small recency bonus. The bonus only affects which 20 candidates are reranked.
5. One reranker batch scores the candidates with `BAAI/bge-reranker-v2-m3`. The retriever returns at most 5 chunks whose raw logit is finite and strictly greater than `min_score`, ordered by descending `rerank_score`.
6. `retrieve_by_year` returns `YearRetrieval` entries with up to 3 hits per detected year, matching `effective_year` exactly.

`min_score` defaults to `0.0` and is an uncalibrated starting threshold. An empty query returns `[]`. A missing or unusable index raises `IndexNotReadyError`. The reranker loads a local model only and does not download weights.

## Preparing an index

The retriever only reads a finished Chroma collection. By default it opens collection `uit_chunks` under `data/chroma`. Each record must have a unique stable ID and non-empty document text. `Retriever.from_chroma` expects a caller-supplied `embed_query` callable that matches the embedding model used for indexing. BM25 is built from the collection snapshot at initialization, so replace the collection offline and construct a new retriever afterward.

## Generation and citations

`app/prompting.py` builds a strict Vietnamese system prompt. The model must use only `<context>`, avoid outside knowledge, return a fixed Vietnamese no-data sentence when evidence is missing, follow the authority priority, handle conflicts by `published_date`, and follow forum attribution rules:

- teacher or staff answers are presented as official guidance and include `display_author`, `author_role`, and the post date;
- student or unknown-role comments are presented cautiously as personal opinions and never as school regulations;
- teacher answers take precedence over student comments when both are present.

Year comparison questions use the Markdown table `| Tiêu chí | Năm X | Năm Y |`. A side without data must contain `Chưa có dữ liệu trong hệ thống`, without inference.

The context format is:

```text
<context>
[1] Tiêu đề: {title}
    Nguồn: {source_name} (source_type: {source_type} | authority_level: {authority_level} | effective_year: {effective_year} | published_date: {published_date})
    Người bình luận: {display_author} (vai trò: {author_role})
    Nội dung: {text}
</context>

Câu hỏi của sinh viên: {user_query}
```

The commenter line is included only for forum sources. All metadata and text are XML-escaped. Year questions render separate `<context>` blocks, each with a `Năm: {year}` header and up to 3 sources.

`generate(question, hits, llm=...)` renders the prompt, calls the LLM, and validates the JSON object `{"answer", "citations", "has_answer"}`. Citation metadata always comes from the source chunk, never from the model. Only indices present in the prompt are accepted. Unknown `[n]` markers are removed; an answer with only unknown markers becomes a no-answer result. `has_answer` must be a boolean, the answer must be non-empty, and at least one valid citation or marker is required. Malformed JSON and missing or blank sources return the fixed no-answer text without calling the model.

The `llm` argument is any callable `(prompt: str) -> str`. Without it, `default_llm()` reads `LLM_BASE_URL`, `LLM_MODEL` (default `Qwen/Qwen2.5-7B-Instruct`), optional `LLM_API_KEY`, `LLM_TEMPERATURE` (default `0.0`; recommended values are `0.0` or `0.1`), and `LLM_TIMEOUT` (default 60 seconds). It calls an OpenAI-compatible `/chat/completions` endpoint through `httpx`. The API key is never included in the prompt. If `LLM_BASE_URL` is missing, `GenerationUnavailableError` is raised. Recommended models are `Qwen/Qwen2.5-7B-Instruct` and `AITeamVN/GRPO-VI-Qwen2-7B-RAG`.

## Evaluation

`app/eval.py` contains pure-Python evaluation helpers:

- `hit_at_k` and `mrr_at_k` score retrieved chunk IDs against relevant IDs;
- `is_abstention` detects the fixed no-data response and common Vietnamese or English abstention phrases;
- `abstention_rate` and `evaluate_abstention` report the fraction of cases where the system abstained;
- `evaluate_cases` returns `EvalSummary` with `hit_at_k`, `mrr_at_k`, `abstention_rate`, and related counts.

## Example

```python
from app.retriever import Retriever
from app.generator import generate
from shared.schema import IndexNotReadyError

def embed_query(text: str) -> list[float]:
    raise NotImplementedError  # use the embedding model that built the index

try:
    retriever = Retriever.from_chroma(embed_query)
except IndexNotReadyError as exc:
    print(f"Retrieval is not available: {exc}")
else:
    hits = retriever.retrieve("Học phí năm nay là bao nhiêu?")
    result = generate("Học phí năm nay là bao nhiêu?", hits)
    print(result.to_json())
```

## Setup and tests

```sh
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The test suite runs offline with synthetic chunks, a fake in-memory index, and fake LLM callables. It does not require Chroma, `rank-bm25`, the BGE model, a live LLM endpoint, or network access. Actual retrieval requires the packages in `requirements.txt`, a compatible index, and a locally available reranker model. Live generation requires an LLM callable or configured OpenAI-compatible endpoint. Neither the live retrieval stack nor a live model endpoint has been verified end to end in this repository.
