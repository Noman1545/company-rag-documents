from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, field_validator

from memory import init_chat_table, load_history, save_message
from rag_tool import (
    get_retrieved_sources,
    search_docs,
    start_source_tracking,
    stop_source_tracking,
)

MAX_TOOL_ROUNDS = 5
SYSTEM_PROMPT = """You are a RAG Knowledge Assistant.
Answer using the indexed company documents. Call search_docs when the user asks
for factual information about those documents. Do not invent facts that are not
supported by retrieved document content. If no relevant information is found,
say so clearly."""


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_chat_table()
    yield


app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)

    @field_validator("session_id", "message")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    sources: list[str]


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return str(content)


@lru_cache(maxsize=1)
def _get_chat_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_retries=2,
    ).bind_tools([search_docs])


def _generate_reply(messages: list[Any]) -> str:
    tool_rounds = 0
    for _ in range(MAX_TOOL_ROUNDS + 1):
        response = _get_chat_model().invoke(messages)
        tool_calls = response.tool_calls
        if not tool_calls:
            return _content_text(response.content)
        if tool_rounds >= MAX_TOOL_ROUNDS:
            raise RuntimeError("The assistant exceeded the maximum number of tool calls.")

        tool_rounds += 1
        messages.append(response)
        for tool_call in tool_calls:
            if tool_call.get("name") != search_docs.name:
                raise RuntimeError(f"Unexpected tool requested: {tool_call.get('name')}")
            tool_call_id = tool_call.get("id")
            if not tool_call_id:
                raise RuntimeError("The model returned a tool call without an ID.")
            tool_args = search_docs.args_schema.model_validate(
                tool_call.get("args", {})
            )
            tool_result = search_docs.func(**tool_args.model_dump())
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call_id,
                )
            )

    raise RuntimeError("The assistant did not return a final response.")


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    message = payload.message
    history = load_history(payload.session_id)
    messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
    for entry in history:
        if entry["role"] == "user":
            messages.append(HumanMessage(content=entry["content"]))
        elif entry["role"] == "assistant":
            messages.append(AIMessage(content=entry["content"]))

    messages.append(HumanMessage(content=message))

    tracking_token = start_source_tracking()
    try:
        try:
            reply = _generate_reply(messages)
        except RuntimeError as error:
            raise HTTPException(
                status_code=502,
                detail="The chat service could not complete the request.",
            ) from error
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail="The chat service could not complete the request.",
            ) from error

        sources = list(dict.fromkeys(get_retrieved_sources()))
        save_message(payload.session_id, "user", message)
        save_message(payload.session_id, "assistant", reply, sources)
        return ChatResponse(
            session_id=payload.session_id,
            reply=reply,
            sources=sources,
        )
    finally:
        stop_source_tracking(tracking_token)
