import argparse
from pathlib import Path

from chromadb import PersistentClient
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENT_PATH = PROJECT_DIR / "sample.txt"
DATABASE_PATH = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "langchain"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index PDF and text documents into the local Chroma database."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="PDF or TXT files to index (defaults to sample.txt).",
    )
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than zero")
    if not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("--chunk-overlap must be at least zero and smaller than --chunk-size")

    load_dotenv(PROJECT_DIR / ".env")

    files = args.files or [DOCUMENT_PATH]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    chunks = []
    summaries = []

    for file_path in files:
        file_path = file_path.resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            documents = PyPDFLoader(str(file_path)).load()
            page_count = len(documents)
        elif suffix == ".txt":
            documents = TextLoader(str(file_path), encoding="utf-8").load()
            page_count = None
        else:
            raise ValueError(f"Unsupported document type: {file_path.suffix}")

        file_chunks = splitter.split_documents(documents)
        chunks.extend(file_chunks)
        summaries.append((file_path.name, page_count, len(file_chunks)))

    if not chunks:
        raise ValueError("No document content found in the provided files.")

    client = PersistentClient(path=str(DATABASE_PATH))
    collection_names = {collection.name for collection in client.list_collections()}
    if COLLECTION_NAME in collection_names:
        client.delete_collection(name=COLLECTION_NAME)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DATABASE_PATH),
        collection_name=COLLECTION_NAME,
    )

    for file_name, page_count, chunk_count in summaries:
        pages = f"{page_count} pages" if page_count is not None else "pages: n/a"
        print(f"{file_name}: {pages}, {chunk_count} chunks")
    print(f"Total: {len(summaries)} files, {len(chunks)} chunks")
    print(f"Database: {DATABASE_PATH}")


if __name__ == "__main__":
    main()