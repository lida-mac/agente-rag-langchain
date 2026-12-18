import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

DOCS_DIR = Path("docs")
COLLECTION_NAME = "knowledge_base"


def load_documents():
    docs = []
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        return docs

    for file_path in DOCS_DIR.iterdir():
        if file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = file_path.name
            docs.extend(loaded)
        elif file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = file_path.name
            docs.extend(loaded)
    return docs


def main():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("Falta DATABASE_URL en el archivo .env")

    raw_docs = load_documents()
    if not raw_docs:
        print("No se encontraron archivos .txt o .pdf en la carpeta docs/.")
        return

    # Justificación: 800 caracteres mantiene contexto suficiente sin inflar tokens;
    # 150 caracteres de solapamiento evita cortar frases importantes entre chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection=database_url,
        use_jsonb=True,
    )
    print(f"Listo: se cargaron {len(chunks)} fragmentos desde {len(raw_docs)} documento(s).")


if __name__ == "__main__":
    main()