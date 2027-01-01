# RAG_UIT

Ask questions in Vietnamese about the University of Information Technology (UIT). RAG_UIT retrieves public regulations, announcements, and forum guidance so answers can point back to their sources. It can also compare rules across years without treating a newer document as evidence for an older one.

## Quickstart

> [!NOTE]
> This walkthrough uses synthetic records and scripted model responses. It needs no model weights, API key, running server, or Chroma index. The sample values are not official UIT rules.

From the repository root, run:

```sh
python -m unittest discover -s tests -p test_part6_integration.py -v
```

The three checks follow a credit-limit comparison across 2013 and 2026, validate the Qwen request format without sending it, and confirm that a question about a missing year gets a no-data response.

## How it works

- **Find relevant sources.** Combine dense and keyword retrieval, then rerank candidates with BGE.
- **Keep versions separate.** Use effective years to find evidence for each side of a comparison. Exclude superseded documents and leave missing years unfilled.
- **Cite or abstain.** Use `Qwen/Qwen2.5-7B-Instruct` as the generation baseline. Check citations against retrieved sources and keep forum guidance distinct from formal policy.

The Python pipeline and offline tests are available now. FastAPI and Streamlit are placeholders, not runnable services.

## Offline data pipeline

The offline pipeline turns collected documents into validated chunks and a dual dense + BM25 index. It lives in `data_pipeline/`, shares its schema and paths in `shared/`, and packages handover artifacts with `scripts/package_bundle.py`.

```sh
python -X utf8 -m data_pipeline.parsers.run_all      # parse sources → data/interim/
python -X utf8 -m data_pipeline.chunking             # interim → data/processed/chunks.jsonl
python -X utf8 -m data_pipeline.validate_chunks      # validate chunks against the schema
python -X utf8 -m data_pipeline.build_index          # dense store + BM25 index
python -X utf8 -m data_pipeline.build_index          # rerun is incremental: "0 new chunks to embed"
python -X utf8 scripts/package_bundle.py             # optional handover bundle
```

- `build_index` supports `--no-dense`, `--no-bm25`, `--limit N`, `--recreate`, `--batch-size N`, and `--test-tokenizer`.
- Pipeline paths and model settings are read from environment variables or an optional `.env` copied from [`.env.example`](.env.example). `.env` stays untracked. `SOURCE_DATA_DIR` selects the read-only input corpus; `data/` stays gitignored.
- Parsers cover PDF (text layer plus Tesseract OCR for scanned pages), web pages, Facebook, and social/forum exports. `run_all.py` stages raw input if needed and is idempotent; `--skip-pdf` skips slow OCR.
- The exported chunk contract is described in [`shared/schema.py`](shared/schema.py). Handover details and commands are in [`shared/HANDOVER_TO_NGUOI_B.md`](shared/HANDOVER_TO_NGUOI_B.md) and [`data_pipeline/INTERIM_CONTRACT.md`](data_pipeline/INTERIM_CONTRACT.md); pipeline conventions are in [`agents(MQ).md`](agents(MQ).md).

## Develop locally

See the [developer guide](docs/developer-guide.md) to prepare a Chroma index, configure a Qwen endpoint, or evaluate retrieval and abstention. The repository ships synthetic fixtures only; crawler code, crawled content, and prepared indexes stay local.
