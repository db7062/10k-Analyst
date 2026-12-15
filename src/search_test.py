from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from config import QDRANT_PATH, COLLECTION, EMBED_MODEL

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True},
)
store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    path=QDRANT_PATH,
    collection_name=COLLECTION,
)


def show(results):
    for doc, score in results:
        m = doc.metadata
        print(f"  [{score:.3f}] {m['ticker']} / {m['section']} / chunk {m['chunk_id']}")
        print(f"     {doc.page_content[:600].replace(chr(10), ' ')}...")
    print()


query = "Tesla Gigafactory Shanghai China production risks"

print("Search 1: all companies")
show(store.similarity_search_with_score(query, k=3))

print("Search 2: only Tesla's risk factors")
tesla_risks = models.Filter(must=[
    models.FieldCondition(key="metadata.ticker", match=models.MatchValue(value="TSLA")),
    models.FieldCondition(key="metadata.section", match=models.MatchValue(value="risk_factors")),
])
show(store.similarity_search_with_score(query, k=3, filter=tesla_risks))
store.client.close()