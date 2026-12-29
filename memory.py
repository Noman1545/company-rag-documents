import json
import os
from pathlib import Path
from typing import Sequence

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv(Path(__file__).resolve().parent / ".env")


def _database_url() -> str:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
    return database_url


def init_chat_table() -> None:
    with psycopg.connect(_database_url()) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGSERIAL PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )


def load_history(session_id: str, limit: int = 20) -> list[dict]:
    if limit < 1:
        raise ValueError("limit must be at least 1")

    with psycopg.connect(_database_url(), row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT role, content, sources_json, created_at
            FROM chat_messages
            WHERE session_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s
            """,
            (session_id, limit),
        ).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"],
            "sources": row["sources_json"],
            "created_at": row["created_at"],
        }
        for row in reversed(rows)
    ]


def save_message(
    session_id: str,
    role: str,
    content: str,
    sources: Sequence[str] | None = None,
) -> None:
    if role not in {"user", "assistant"}:
        raise ValueError("role must be 'user' or 'assistant'")

    with psycopg.connect(_database_url()) as connection:
        connection.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, sources_json)
            VALUES (%s, %s, %s, %s::jsonb)
            """,
            (session_id, role, content, json.dumps(list(sources or []))),
        )
