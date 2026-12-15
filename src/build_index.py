import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from config import (RAW_DIR, QDRANT_PATH, COLLECTION, EMBED_MODEL,
                    CHUNK_SIZE, CHUNK_OVERLAP, TICKERS, SECTIONS)

# 1. Load each section file as one big Document with metadata
docs = []
for ticker in TICKERS:
    meta = json.loads((RAW_DIR / ticker / "meta.json").read_text(encoding="utf-8"))
    for section in SECTIONS:
        path = RAW_DIR / ticker / f"{section}.txt"
        if not path.exists():
            continue
        docs.append(Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={
                "ticker": ticker,
                "company": meta["company"],
                "section": section,
                "period_of_report": meta["period_of_report"],
            },
        ))
print(f"Loaded {len(docs)} section documents")

# 2. Split into chunks (metadata is copied onto every chunk)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)
chunks = splitter.split_documents(docs)
for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = i
print(f"Split into {len(chunks)} chunks")

# 3. Embedding model on the GPU, vectors normalized
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True},
)

# 4. Embed every chunk and store it in Qdrant (local mode)
QdrantVectorStore.from_documents(
    chunks,
    embeddings,
    path=QDRANT_PATH,
    collection_name=COLLECTION,
    force_recreate=True,
)
print(f"Stored {len(chunks)} chunks in {QDRANT_PATH}/{COLLECTION}")