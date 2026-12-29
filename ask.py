import time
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


def ask_question(query: str, k: int = 3) -> dict:
    results = db.similarity_search(query, k=k)
    if not results:
        return {
            "answer": "Yeh maloomat documents mein maujood nahi hai.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[Source {i}]: {doc.page_content}" for i, doc in enumerate(results, 1)
    )
    sources = list({doc.metadata.get("source", "sample.txt") for doc in results})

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
    for q in ["Leave policy kya hai?", "CEO ki salary kya hai?"]:
        res = ask_question(q)
        print(f"\nQ: {q}")
        print("A:", res["answer"])
        print("Sources:", res["sources"])