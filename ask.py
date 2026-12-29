import argparse
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleModelNotFoundError,
)
from google.genai.errors import ServerError

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)

CHAT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash")


def generate_answer(prompt: str) -> str:
    last_error = None

    for model_name in CHAT_MODELS:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            max_retries=2,
        )

        for attempt in range(2):
            try:
                content = llm.invoke(prompt).content
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    text_parts = [
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict)
                    ]
                    return "\n".join(part for part in text_parts if part)
                return str(content)
            except (GoogleAPIError, GoogleModelNotFoundError, ServerError) as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(2)

    raise RuntimeError(
        "Gemini model abhi available nahi hai. Thodi der baad dobara try karein."
    ) from last_error


def ask_question(query: str, k: int = 5, source: str | None = None) -> dict:
    search_filter = None
    if source:
        metadatas = db.get(include=["metadatas"]).get("metadatas") or []
        source_name = Path(source).name.casefold()
        matching_sources = list(
            dict.fromkeys(
                metadata["source"]
                for metadata in metadatas
                if metadata
                and "source" in metadata
                and Path(str(metadata["source"])).name.casefold() == source_name
            )
        )
        if not matching_sources:
            return {
                "answer": "Yeh maloomat documents mein maujood nahi hai.",
                "sources": [],
            }
        search_filter = {"source": {"$in": matching_sources}}

    results = db.similarity_search(query, k=k, filter=search_filter)
    if not results:
        return {
            "answer": "Yeh maloomat documents mein maujood nahi hai.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[Source {i}]: {doc.page_content}" for i, doc in enumerate(results, 1)
    )
    sources = list(
        dict.fromkeys(doc.metadata.get("source", "sample.txt") for doc in results)
    )

    prompt = f"""
Tum aik Company Docs Assistant ho.
Sirf niche diye gaye CONTEXT ki bunyad par jawab do.
Agar jawab context mein maujood na ho, to saaf kaho: "Yeh maloomat documents mein maujood nahi hai."
Andaza bilkul mat lagao.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    try:
        answer = generate_answer(prompt)
    except RuntimeError as exc:
        answer = str(exc)

    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a question about company docs.")
    parser.add_argument("query", nargs="*", help="Question to ask.")
    parser.add_argument(
        "--question",
        help="Question to ask (alternative to positional input).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of chunks to retrieve.",
    )
    parser.add_argument(
        "--source",
        help="Limit retrieval to a source filename, such as a PDF name.",
    )
    args = parser.parse_args()

    if bool(args.query) == bool(args.question):
        parser.error("provide either a positional question or --question")
    if args.k < 1:
        parser.error("--k must be at least 1")

    question = args.question or " ".join(args.query)
    result = ask_question(question, k=args.k, source=args.source)
    print(f"\nQ: {question}")
    print("A:", result["answer"])
    print("Sources:", result["sources"])