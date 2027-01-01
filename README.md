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

## Develop locally

See the [developer guide](docs/developer-guide.md) to prepare a Chroma index, configure a Qwen endpoint, or evaluate retrieval and abstention. The repository ships synthetic fixtures only; crawler code, crawled content, and prepared indexes stay local.
