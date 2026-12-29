# Company RAG Document

A Python RAG application that answers questions from company documents using
Google Gemini embeddings and ChromaDB.

## Features

- Loads text documents and splits them into searchable chunks
- Creates embeddings with `models/gemini-embedding-001`
- Stores and retrieves vectors with ChromaDB
- Answers questions with Gemini chat models
- Falls back to another chat model when a model is unavailable
- Provides a FastAPI HTTP endpoint

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key

## Setup

```powershell
uv sync
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Keep the API key private. `.env` is excluded from Git.

Before running the application, make sure `chroma_db/` contains the indexed
document data. To create or refresh the index, run:

```powershell
uv run python test_rag.py
```

`test_rag.py` reads `sample.txt`, splits it into chunks, creates Gemini
embeddings, and persists the ChromaDB collection in `chroma_db/`.

## Run the RAG script

```powershell
uv run python ask.py
```

The script prints answers and source files for the sample questions.

## Run the API

```powershell
uv run uvicorn main:app --reload
```

Open:

- API documentation: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

Example request:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"Leave policy kya hai?","k":3}'
```

## Project Files

- `test_rag.py` - indexes `sample.txt` into ChromaDB
- `ask.py` - retrieves context and generates answers
- `main.py` - exposes the application through FastAPI
- `sample.txt` - example company document
- `chroma_db/` - persistent local vector database