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

## Open the research desk

```sh
python -m pip install "streamlit>=1.50"
python -m streamlit run app/ui.py
```

Open [127.0.0.1:8501](http://127.0.0.1:8501). The interface and answers default to Vietnamese; select **English** to switch both. Try a credit-limit comparison and open its citations. Demo mode uses synthetic records and does not call a model. To connect your own index and local Qwen server, follow the [UI setup](docs/developer-guide.md#launch-the-ui). FastAPI is still a placeholder.

## Develop locally

See the [developer guide](docs/developer-guide.md) to prepare a Chroma index, configure a Qwen endpoint, or evaluate retrieval and abstention. The repository ships synthetic fixtures only; crawler code, crawled content, and prepared indexes stay local.
