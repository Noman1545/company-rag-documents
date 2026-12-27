# Company RAG Document

A small document-questioning example that embeds `sample.txt` with Google's
Gemini embedding API, stores the vectors in Chroma, and retrieves the most
relevant passages for a query.

## Setup

Requires Python 3.14 or newer and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
```

Set `GOOGLE_API_KEY` in a local `.env` file or in your shell environment. Keep
the key private; `.env` is excluded from Git.

## Run

```powershell
uv run python test_rag.py
```

The script loads `sample.txt`, creates embeddings using
`models/gemini-embedding-001`, saves the Chroma collection in `chroma_db/`, and
prints the top matching passages for its sample query.