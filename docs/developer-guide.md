# Developer guide

[Back to RAG_UIT](../README.md)

This guide covers the Python retrieval and generation pipeline, the [Streamlit research desk](../app/ui.py), and the local FastAPI API in [`app/api.py`](../app/api.py).

## Set up and test

From the repository root, preferably in a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
```

The full suite runs offline once dependencies are installed. It does not need model weights, a Chroma index, or a live LLM endpoint. The [Quickstart](../README.md#quickstart) exercises a smaller integration suite with synthetic records and mocked model responses.

## Launch the UI

From the repository root, run `python -m streamlit run app/ui.py` and open `http://127.0.0.1:8501`. The workbench uses three panes on desktop and stacks them on narrower screens. The checked-in configuration binds to loopback and disables Streamlit usage statistics. No sign-in is required for local use. Add authentication and access controls before exposing the app to other users.

**Language.** Vietnamese is the default. Choose **English** to switch labels, sample questions, and answers for the session. Switching language clears the previous answer and citations; run another lookup to see the answer in the selected language. Source titles and excerpts retain their original language. The selection does not translate questions or change how the index retrieves evidence.

**Demo.** With Streamlit 1.50 or newer installed, the UI opens in demo mode. Select one of the three sample questions and click **Tra cứu** or **Look up**. The examples use synthetic records and scripted answers. They require no index, model weights, or model server, and do not send model requests.

**Local retrieval.** Install `requirements.txt`; prepare the pipeline index with `python -X utf8 -m data_pipeline.build_index` (`data/vector_store/chroma`, collection `uit_rag`, and `data/bm25_index.pkl`); make BGE embedding and reranker weights available locally; and set `RAG_UIT_EMBEDDING_MODEL` to the local embedding model directory used to build the index (or rely on `EMBEDDING_MODEL`, default `BAAI/bge-m3`). The UI opens the pipeline index read-only; query embeddings use the same model as the index. Missing or corrupt artifacts raise `IndexNotReadyError`. Start your local OpenAI-compatible Qwen server, set `LLM_BASE_URL`, then select **Chỉ mục cục bộ** or **Local index**. The UI requests answers in the selected language; the model’s output and retrieval quality depend on the local setup. This mode never falls back to demo results.

The UI accepts only literal loopback IPs (`127.0.0.1` or `[::1]`) for `LLM_BASE_URL`, with no credentials, query, or fragment in the URL. It does not use HTTP proxy environment variables or send API keys over plaintext HTTP. Use a curated, redacted index even when the server runs locally. Citation cards suppress links that contain query parameters or fragments, but the UI does not redact source titles, excerpts, or URL paths. Forum cards distinguish inferred staff roles from student or unknown roles; none are official policy. These restrictions apply to the UI, not to direct use of the Python client. Do not put credentials in the base URL or use plaintext HTTP to reach a remote model.

## Prepare an index

1. Load JSONL with [`load_chunks()`](../data_pipeline/chunking.py). It accepts flat and nested records. Pass a `ChunkingConfig` to split documents into stable chunks; its defaults are 800 characters, 100 characters of overlap, and a minimum chunk length of 40.
2. Pass the chunks and an `embed_documents` callable to [`build_index()`](../data_pipeline/build_index.py). It validates metadata and embedding batches, dimensions, and finite values. It does not load an embedding model or call a network service on its own. **This deletes and recreates the target collection; it is not an atomic replacement.** Build into a separate target or take the existing collection offline first.
3. For pipeline artifacts (`data/vector_store/chroma`, collection from `COLLECTION_NAME`, default `uit_rag`, plus `data/bm25_index.pkl`), open the index with [`Retriever.from_pipeline_index()`](../app/retriever.py), also available as [`app.pipeline_index.open_pipeline_index()`](../app/pipeline_index.py). Access is read-only; missing or corrupt artifacts raise `IndexNotReadyError`. Query embeddings use the embedding model that built the index (`EMBEDDING_MODEL`, e.g. `BAAI/bge-m3` or a local directory, with the `shared.config` embedding settings); BM25 loads `data/bm25_index.pkl` and queries with tokenizer `uit_vn_regex_v2`, which keeps course codes such as `IT007`/`CS116` and document numbers as single tokens. For a custom index, [`Retriever.from_chroma(embed_query)`](../app/retriever.py) remains available; use the same embedding model for indexing and query search. Its default collection is `uit_chunks` under `data/chroma/`, and its BM25 takes a snapshot at initialization; create a new retriever after rebuilding the collection.
4. Make `BAAI/bge-reranker-v2-m3` available in the local model cache, or pass a compatible local model directory as `reranker_model`. Weights load on the first rerank, not when the retriever opens.

The [six sample records](../data/mock_chunks.jsonl) are synthetic, including both regulation versions, a Facebook announcement, two forum examples, and a secondary guide. Do not use their values as official guidance or as a training dataset.

## Retrieve and compare

- Queries use NFC normalization, lowercase, collapsed whitespace, and whole-token expansion from [`app/uit_synonyms.json`](../app/uit_synonyms.json). Vietnamese diacritics stay intact.
- Dense Chroma and sparse BM25 search run in parallel. Reciprocal Rank Fusion (`k = 60`) merges up to 20 candidates per backend and deduplicates by `chunk_id`. Year and lifecycle filters run after candidate selection, so eligible documents below both cutoffs can be missed.
- Normal questions retrieve `active` chunks. Year-specific queries and comparisons can also include `archived` chunks; `superseded` chunks are always excluded. Legacy `current` means `active`. If top-level and nested statuses disagree, the most restrictive wins.
- A specified year must match `effective_year` exactly. It is read from metadata (1900–2099), never inferred from `published_date` at retrieval time. The offline chunker writes `metadata.status` and, when available, `metadata.effective_year` at ingestion: an explicit `status` or `effective_year` on the document, section, `meta`, or `section.meta` (most restrictive status wins; explicit year wins) is validated and copied, otherwise `effective_year` comes from the resolved section or document ISO date and is omitted when no valid date exists. Invalid lifecycle values reject the document and are logged in the chunking stats without echoing the source value. `flatten_metadata()` forces `status` into dense metadata and normalizes `effective_year` to an integer. A range such as `2025–2026` stays intact and does not by itself trigger a comparison. Time cues such as `mới nhất` allow a small publication-date boost.
- The local `BAAI/bge-reranker-v2-m3` reranks up to 20 candidates per search. `retrieve()` returns at most five unique hits with finite scores strictly above `min_score` (default `0.0`, not calibrated). Empty queries return no hits. An unavailable index or reranker raises `IndexNotReadyError`. The reranker does not download weights.

For a comparison, `retrieve_by_year()` searches each requested year separately and returns up to three hits per year by default. It keeps empty year groups instead of filling them with evidence from another year.

```python
from app.generator import generate
from app.retriever import Retriever


def compare_years(retriever: Retriever) -> str:
    question = "So sánh số tín chỉ tối đa năm 2013 và 2026"
    groups = retriever.retrieve_by_year(question)
    hits = [hit for group in groups for hit in group.hits]
    return generate(question, hits, max_hits=max(1, 3 * len(groups))).to_json()
```

For a normal question, pass `retriever.retrieve(question)` directly to `generate()`.

## Source authority

| Level | Intended use in a curated index |
| --- | --- |
| `high` | Official UIT documents on `uit.edu.vn` and its subdomains |
| `medium_high` | Guidance from likely teacher or staff accounts on the UIT forum |
| `medium` | Official UIT, faculty, or office Facebook announcements |
| `low` | Secondary sources and reference material |
| `community` | Student or unknown-role comments, plus records with rejected URLs |

Forum roles are inferred from account names, not verified identities. `system` and common placeholders are untrusted. Recognized student IDs in author fields are masked as `Sinh viên (1234****)`; Unicode variants may be masked without inferring a student role. Name masking is not comprehensive: unusual labels or separated IDs can escape it. Post text, titles, other metadata fields, and URLs are not covered by it.

Citation URLs must pass HTTP(S) URL validation. Rejected URLs are omitted from citations. A record declared as a forum post without a valid URL may still carry a forum label and commenter attribution, but stays at `community`. Treat this as unverified metadata, not proof that the post came from UIT. Likewise, a valid hostname does not establish document authenticity or Facebook page ownership. Use a curated index and review or redact records before sending them to any LLM endpoint.

## Generate answers and citations

[`app/prompting.py`](../app/prompting.py) separates policy from evidence. The prompt escapes question text and source fields, groups evidence in `<context>` blocks by year, and numbers sources as `[1]`, `[2]`, and so on. It instructs the LLM to answer in Vietnamese from the supplied context, identify forum guidance as distinct from formal policy, and show both sources when newer information conflicts with an older rule. Comparison tables keep a column for each requested year and use `Chưa có dữ liệu trong hệ thống` when evidence is missing.

[`generate()`](../app/generator.py) parses one JSON object, optionally wrapped in a single code fence, up to 65,536 characters. An accepted answer needs `has_answer: true`, nonempty text, and a valid source reference. Inline markers take precedence over the `citations` list: a valid marker suffices without the list, and an answer whose markers are all invalid is rejected even if the list contains a valid entry. Citation metadata comes from retrieved chunks. These checks validate references, not whether every claim follows from its source.

If no evidence qualifies, generation skips the model. Abstention or malformed model content returns the fixed Vietnamese no-data response. Transport failures and malformed HTTP response envelopes can still raise errors.

### Configure Qwen

[`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) is the generation baseline, not the embedding model or reranker. Once a model server is running, set these values (PowerShell example):

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
$env:LLM_TEMPERATURE = "0.0"
```

The client uses an OpenAI-compatible `/chat/completions` endpoint. It sends policy as a `system` message and evidence and question as a `user` message. Optional `LLM_API_KEY` goes in the authorization header; `LLM_TIMEOUT` defaults to 60 seconds. HTTP responses must be uncompressed ordinary JSON and at most 1 MiB, independent of the model-content character limit. Use `llm=...` to inject a callable for offline tests. With usable evidence but no callable or configured endpoint, generation raises `GenerationUnavailableError`. The live retrieval stack and live model endpoint have not been verified end to end on this machine when pipeline artifacts are missing.

### Fine-tune and evaluate

Build training inputs with `app.generator.build_prompt()` and `app.prompting.split_prompt_messages()`. Append an `assistant` message containing the expected JSON, then apply the Qwen tokenizer's chat template. Train evidence use, citation, and abstention; keep changing rules and numbers in the index. Keep real training examples and checkpoints local. Hold out entire documents and their revisions, then compare base and tuned models on the same questions, retrieved evidence, and decoding settings.

[`app/eval.py`](../app/eval.py) reports `Hit@K` and `MRR@K` against relevant chunk IDs, and `Abstention Rate` across evaluation cases. Track accuracy and citation support separately: better retrieval scores do not guarantee better answers.

## HTTP API

[`app/api.py`](../app/api.py) is a FastAPI app over the same pipeline index as the research desk. Launch it on loopback only:

```sh
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Số tín chỉ tối đa là bao nhiêu?", "language": "vi"}'
```

- `GET /health` returns `{"status":"ok"}` and loads no model or index.
- `POST /query` takes JSON `{"question": str, "language": "vi"|"en"}`: `question` is required and limited to 600 characters after stripping; `language` defaults to `vi`. Success returns `{"answer": str, "citations": [{index, title, source_type, source_url, published_date, excerpt}], "has_answer": bool}`.
- `422` errors: `question_required`, `question_too_long`, `too_many_years`.
- `503` errors: `index_unavailable`, `llm_unavailable`, `loopback_required`, `key_requires_https`, `check_llm_config`, `embedding_path_required`, `embedding_unavailable`, `local_setup_failed`.
- `502` error: `generation_failed`.

The server is meant for local use. It has no authentication and no permissive CORS. Add authentication and access controls before exposing it. As with the UI, `LLM_BASE_URL` must be a literal loopback IP (`127.0.0.1` or `[::1]`) with no credentials, query, or fragment; API keys are not sent over plaintext HTTP, and proxy environment variables are not used for the model connection.

### Smoke check

[`scripts/smoke_loopback.py`](../scripts/smoke_loopback.py) checks the local setup without secrets:

```sh
python scripts/smoke_loopback.py --check     # artifacts and settings, no network
python scripts/smoke_loopback.py --offline   # synthetic loopback smoke with a stub local OpenAI-compatible server
python scripts/smoke_loopback.py --live      # open_local_index + local Qwen + answer_question
```

`--live` needs real pipeline artifacts, local embedding and reranker weights, and a running local Qwen server; it reports blocked when artifacts are missing.

## Offline data pipeline

The offline pipeline under `data_pipeline/` prepares chunks and indexes for the retrieval layer:

| Stage | Command | Output |
| --- | --- | --- |
| Parse sources | `python -X utf8 -m data_pipeline.parsers.run_all` | `data/interim/` |
| Chunk | `python -X utf8 -m data_pipeline.chunking` | `data/processed/chunks.jsonl` |
| Validate | `python -X utf8 -m data_pipeline.validate_chunks` | validation report and sample chunks |
| Build index | `python -X utf8 -m data_pipeline.build_index` | `data/vector_store/` and `data/bm25_index.pkl` |
| Package handover | `python -X utf8 scripts/package_bundle.py` | `deliverables/` bundle |

Chunking derives `metadata.status` and `metadata.effective_year` for each chunk from optional document or section fields (`status`, `effective_year`, directly or under `meta`), falling back to the section/document date for the year. Dense indexing compares only `content_hash` for incremental runs, so an existing collection built before this metadata existed keeps its old records until you rebuild it with `--recreate`, delete it, or the chunk text changes and produces a new `content_hash`.

Paths, embedding settings, OCR settings, and chunking thresholds come from optional `.env` values documented in [`.env.example`](../.env.example). `SOURCE_DATA_DIR` points at the read-only collected corpus and is never modified. The pipeline uses the strict `Chunk` contract exposed by [`shared/schema.py`](../shared/schema.py): `Chunk.model_validate()` validates JSONL records and `Chunk.model_dump()` serializes the pipeline field order. The retrieval `Chunk` dataclass keeps working for positional construction, including strict validation when pipeline-only keyword fields are supplied.

`data_pipeline.build_index` exposes the offline dense/BM25 builders (`build_dense`, `build_bm25`, `tokenize_vi`) alongside the mock-friendly `build_index()` API described above. Offline flags include `--no-dense`, `--no-bm25`, `--limit N`, `--recreate`, `--batch-size N`, and `--test-tokenizer`. `chromadb`, `rank_bm25`, and embedding model weights are imported or loaded only when the corresponding command runs, so unit tests do not need those dependencies or network access.

## Repository boundaries

Keep crawled content, crawler code, logs, prepared indexes, model checkpoints, and credentials out of commits. [`shared/schema.py`](../shared/schema.py) defines chunk metadata; [`shared/config.py`](../shared/config.py) defines LLM settings. `.env` is ignored; `.env.example` documents safe defaults only. The offline test suite uses synthetic fixtures only.
