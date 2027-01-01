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

Forum roles are inferred from the account name, not verified identities:

- A name made of 7–10 ASCII digits is treated as a student ID: role `sinh_vien`, authority `community`, display name `Sinh viên ({first 4 digits}****)`. Redaction in author fields also handles Unicode decimal digits and compatibility forms of student labels without using those variants to infer a student role. Post text, titles, and URLs are not covered by this redaction.
- `system`, system-style aliases, and common placeholders such as `Guest` and `Thành viên` are untrusted: role `chua_ro`, authority `community`.
- Other names containing letters are treated as likely teacher or staff accounts: role `giang_vien_can_bo`, authority `medium_high`.
- Missing or unrecognized names stay at `community`; the fallback display name for an empty account name is `Thành viên`.

Declared authority cannot override host or forum role classification. Citation URLs require HTTP(S), an ASCII URL authority, and at most 8,192 characters. A record with a rejected URL is classified as `community` and cited without a link. Records marked as forum posts keep their commenter attribution even when the link is missing or rejected, but cannot receive staff authority without a valid forum host. The `high` and `medium` levels assume a curated index: a hostname does not verify that a document is an official regulation or that a Facebook page belongs to UIT.

Chunk status is one of `active`, `archived`, or `superseded`. Legacy `current` maps to `active`. If top-level and metadata statuses differ, the more restrictive status wins (`superseded`, then `archived`, then `active`). Normal questions retrieve only `active` chunks; year-specific and comparison questions also retrieve `archived` chunks. `superseded` chunks are never retrieved. `effective_year` is read only from metadata in the range 1900–2099 and is never inferred from `published_date`.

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
2. `plan_retrieval` detects explicit years and comparison cues. Normal questions search `active` chunks; questions about years or older versions also search `archived` chunks. An academic-year range such as `2025–2026` stays intact in each subquery and does not by itself imply a comparison.
3. For each search, dense and sparse backends run in parallel, each returning up to 20 candidates. Results are merged by `chunk_id` with Reciprocal Rank Fusion (`k = 60`). Lifecycle and year filtering operate on those candidates, so qualifying chunks ranked outside both top-20 lists can be missed.
4. Status and effective-year filters run before reranking. An explicit year requires an exact `effective_year` match, so undated chunks never count as evidence for a specific year. Time cues such as `mới nhất`, `hiện tại`, `năm nay`, `học kỳ này`, or an explicit year add a small publication-date bonus before selecting up to 20 candidates for reranking.
5. `BAAI/bge-reranker-v2-m3` scores each search in one batch. `retrieve()` returns at most 5 unique chunks sorted by descending `rerank_score`; only finite scores strictly above `min_score` qualify.
6. Use `retrieve_by_year()` for comparisons. It returns up to 3 hits per detected year by default, including an empty result for any requested year without matching evidence. Flatten those groups in year order when passing hits to `generate()`; unlike the flat retrieval cutoff, this preserves each year's evidence.

`min_score` defaults to `0.0` and is an uncalibrated starting threshold. An empty query returns `[]`. A missing or unusable index raises `IndexNotReadyError`. The reranker loads a local model only and does not download weights.

## Preparing an index

The retriever only reads a finished Chroma collection. By default it opens collection `uit_chunks` under `data/chroma`. Each record must have a unique stable ID and non-empty document text. `Retriever.from_chroma` expects a caller-supplied `embed_query` callable that matches the embedding model used for indexing. BM25 is built from the collection snapshot at initialization, so replace the collection offline and construct a new retriever afterward.

## Generation and citations

`app/prompting.py` builds a strict Vietnamese system prompt. The model must use only `<context>`, avoid outside knowledge, return a fixed Vietnamese no-data sentence when evidence is missing, follow the authority priority, handle conflicts by `published_date`, and follow forum attribution rules:

- answers attributed to likely teachers or staff are presented as forum guidance, with `display_author`, `author_role`, and the post date; they do not replace formal UIT regulations;
- student or unknown-role comments are presented cautiously as personal opinions and never as school regulations;
- teacher answers take precedence over student comments when both are present.

Year comparisons use a Markdown table (`| Tiêu chí | Năm X | Năm Y |`) with one column per requested year. A year without evidence must show `Chưa có dữ liệu trong hệ thống`, without inference.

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

Only forum sources include the commenter line. Metadata, source text, and the question are XML-escaped. Explicit years use separate `<context>` blocks labeled `Năm: {year}`; chunks for other years are excluded. Each block can hold up to 3 sources within the global `max_hits` budget (default 5). Set `max_hits=3 * len(year_groups)` when you want to pass all default results from `retrieve_by_year()`.

`generate(question, hits, llm=...)` renders the prompt and validates the model's JSON response with fields `answer`, `citations`, and `has_answer`. Citation metadata comes from the source chunk, not the model. Unknown `[n]` markers are removed; an answer with only unknown markers is rejected. An accepted answer needs `has_answer: true`, non-empty text, and at least one valid citation or marker. With no usable evidence the model is not called. A model abstention or malformed response also returns the fixed no-data text with no citations. The parser accepts one top-level JSON object, optionally wrapped in a single enclosing code fence, with a 65,536-character limit on the raw model output. Citation validation checks source indices; it does not prove every claim follows from the cited evidence.

## Qwen serving and fine-tuning

[`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) is the generation baseline and the starting checkpoint for fine-tuning. It does not replace the embedding model or BGE reranker.

Serve Qwen through an OpenAI-compatible chat endpoint and configure the app, for example in PowerShell:

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
$env:LLM_TEMPERATURE = "0.0"
```

`default_llm()` sends the policy as a `system` message and the context and question as a `user` message. Optional `LLM_API_KEY` goes in the authorization header; `LLM_TIMEOUT` defaults to 60 seconds. The client reads the ordinary JSON response incrementally, requires an uncompressed body, and rejects bodies larger than 1 MiB before JSON decoding. This byte limit is separate from the 65,536-character limit on model output. Set `LLM_MODEL` to the served model name to use a fine-tuned checkpoint with the same interface. For offline tests, pass an `llm` callable instead. With usable evidence but neither an endpoint nor a callable, generation raises `GenerationUnavailableError`.

For supervised fine-tuning, build the inference prompt with `app.generator.build_prompt(question, hits)` and convert it to chat messages with `app.prompting.split_prompt_messages(prompt)`. Append one `assistant` message containing only the expected JSON, then format the messages with Qwen's tokenizer and chat template. Train on how to use evidence, cite it, and abstain when it is missing; keep changing rules and figures in the retrieval index rather than relying on model memory. Hold out documents and their near-duplicate revisions from training, then compare base and fine-tuned Qwen on the same Vietnamese questions, retrieved contexts, and decoding settings. Track answer accuracy, citation validity, and failures to abstain alongside retrieval metrics. Keep training examples containing real UIT data and checkpoints local. The bundled mock chunks are test fixtures, not a training dataset.

## Evaluation

`app/eval.py` contains pure-Python evaluation helpers:

- `hit_at_k` and `mrr_at_k` score retrieved chunk IDs against relevant IDs;
- `is_abstention` detects the fixed no-data response and common Vietnamese or English abstention phrases;
- `abstention_rate` and `evaluate_abstention` report the fraction of cases where the system abstained;
- `evaluate_cases` returns `EvalSummary` with `hit_at_k`, `mrr_at_k`, `abstention_rate`, and related counts.

## Example

Given a prepared index, construct `Retriever.from_chroma(embed_query)` with the same embedding model used to build it. For a year comparison, pass the grouped results to the generator:

```python
from app.generator import generate
from app.retriever import Retriever


def compare_years(retriever: Retriever) -> str:
    question = "So sánh số tín chỉ tối đa năm 2013 và 2026"
    groups = retriever.retrieve_by_year(question)
    hits = [hit for group in groups for hit in group.hits]
    return generate(question, hits, max_hits=max(1, 3 * len(groups))).to_json()
```

Normal questions can pass `retriever.retrieve(question)` directly to `generate`. To run the comparison path against synthetic data without model weights or a Chroma index, run `python -m unittest discover -s tests -p test_part6_integration.py -v`.

## Setup and tests

```sh
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The test suite runs offline with synthetic chunks, a fake in-memory index, and fake LLM callables. It does not require Chroma, `rank-bm25`, the BGE model, a live LLM endpoint, or network access. Actual retrieval requires the packages in `requirements.txt`, a compatible index, and a locally available reranker model. Live generation requires an LLM callable or configured OpenAI-compatible endpoint. Neither the live retrieval stack nor a live model endpoint has been verified end to end in this repository.
