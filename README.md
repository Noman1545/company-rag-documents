# Company RAG Document

A Python RAG application that answers questions from company documents using
Google Gemini embeddings and ChromaDB, with a FastAPI chat endpoint and
PostgreSQL-backed conversation history.

## Features

- Loads PDF and text documents and splits them into searchable chunks
- Creates embeddings with `models/gemini-embedding-001`
- Stores and retrieves vectors with ChromaDB
- Answers questions with Gemini chat models
- Tracks sources retrieved for each chat request
- Saves chat history in PostgreSQL
- Provides FastAPI chat and question-answering endpoints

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
DATABASE_URL=postgresql://user:password@localhost:5432/company_rag
```

Set `DATABASE_URL` to a PostgreSQL database the application can access. The
chat API creates its `chat_messages` table on startup. Keep credentials
private; `.env` is excluded from Git.

## Ingest documents

The default command indexes `sample.txt`:

```powershell
uv run python ingest.py
```

Pass one or more PDF or TXT paths to index other documents. Chunk size and
overlap can be configured:

```powershell
uv run python ingest.py .\documents\policy.pdf .\documents\handbook.txt `
  --chunk-size 800 --chunk-overlap 100
```

Ingestion replaces the `langchain` collection in `chroma_db/` on each run to
avoid duplicate chunks. Do not run ingestion while the API is using that
collection.

## Ask a question from the CLI

```powershell
uv run python ask.py "What is the cloud policy?"
uv run python ask.py --question "What is the cloud policy?" --source policy.pdf
```

The CLI retrieves five chunks by default; use `--k` to change that.

## Run the chat API

```powershell
uv run uvicorn chat_api:app --reload
```

Send a message with a stable session ID to preserve conversation history:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"session_id":"demo-session","message":"What is the cloud policy?"}'
```

The response contains `session_id`, `reply`, and retrieved `sources`.

## Legacy question-answering API

The existing `/ask` API remains available through:

```powershell
uv run uvicorn main:app --reload
```

Its API documentation and health check are available at:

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

- `ingest.py` - indexes PDF and TXT documents into ChromaDB
- `rag_tool.py` - provides the LangChain document search tool
- `memory.py` - stores and loads PostgreSQL chat history
- `chat_api.py` - exposes the session-based chat API
- `ask.py` - retrieves context and generates CLI answers
- `main.py` - exposes the legacy `/ask` API through FastAPI
- `sample.txt` - example company document
- `chroma_db/` - persistent local vector database
