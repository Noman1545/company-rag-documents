from contextvars import ContextVar, Token
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.tools import tool

DATABASE_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "langchain"

load_dotenv(Path(__file__).resolve().parent / ".env")

_retrieved_sources: ContextVar[tuple[str, ...] | None] = ContextVar(
    "retrieved_sources",
    default=None,
)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(
    persist_directory=str(DATABASE_PATH),
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
)


def start_source_tracking() -> Token[tuple[str, ...] | None]:
    return _retrieved_sources.set(())


def get_retrieved_sources() -> list[str]:
    return list(_retrieved_sources.get() or ())


def stop_source_tracking(token: Token[tuple[str, ...] | None]) -> None:
    _retrieved_sources.reset(token)


@tool
def search_docs(query: str, k: int = 5) -> str:
    """Search indexed company documents for information relevant to a query."""
    if not 1 <= k <= 10:
        raise ValueError("k must be between 1 and 10")

    documents = db.similarity_search(query, k=k)
    if not documents:
        return "No matching information was found in the indexed documents."

    sources = tuple(
        dict.fromkeys(
            str(document.metadata["source"])
            for document in documents
            if document.metadata.get("source")
        )
    )
    current_sources = _retrieved_sources.get()
    if current_sources is not None:
        _retrieved_sources.set(tuple(dict.fromkeys((*current_sources, *sources))))

    return "\n\n".join(
        f"[Source: {document.metadata.get('source', 'unknown')}]\n"
        f"{document.page_content}"
        for document in documents
    )
