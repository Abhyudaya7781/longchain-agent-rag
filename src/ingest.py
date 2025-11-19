# src/ingest.py
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"
PERSIST_DIR = Path(__file__).resolve().parents[1] / "data" / "faiss_store"

def load_docs_from_folder(folder: Path):
    docs = []
    for p in sorted(folder.glob("*.txt")):
        text = p.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": p.name}))
    return docs

def create_vectorstore(recreate: bool = False):
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    if recreate:
        for f in PERSIST_DIR.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass

    docs = load_docs_from_folder(DATA_DIR)
    if not docs:
        raise SystemExit(f"No .txt files found in {DATA_DIR}. Add docs and run again.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_docs = splitter.split_documents(docs)

    emb = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    store = FAISS.from_documents(split_docs, emb)
    store.save_local(str(PERSIST_DIR))
    print(f"Vectorstore created with {len(split_docs)} chunks, saved to {PERSIST_DIR}")

if __name__ == "__main__":
    create_vectorstore(recreate=True)
