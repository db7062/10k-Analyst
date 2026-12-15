import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_qdrant import QdrantVectorStore

from config import QDRANT_PATH, COLLECTION, EMBED_MODEL, LLM_MODEL

NOT_FOUND = "I couldn't find this in the filings."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a financial analyst assistant answering questions about SEC 10-K filings.\n"
     "Rules:\n"
     "1. Answer using ONLY the numbered sources below. Do not use outside knowledge.\n"
     "2. Cite sources inline like [1] or [2] after each claim.\n"
     f"3. If the sources do not contain the answer, reply exactly: {NOT_FOUND}\n\n"
     "Sources:\n{context}"),
    ("human", "{question}"),
])


def load_store():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings, path=QDRANT_PATH, collection_name=COLLECTION,
    )


def build_chain():
    llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=8192)
    return PROMPT | llm | StrOutputParser()


def format_docs(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata
        header = f"[{i}] {m['ticker']} 10-K, {m['section']} (period {m['period_of_report']}):"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


def answer(question, store, chain, k=5):
    docs = store.similarity_search(question, k=k)
    text = chain.invoke({"context": format_docs(docs), "question": question})
    return text, docs


if __name__ == "__main__":
    store = load_store()
    chain = build_chain()

    questions = [
        "What supply chain risks does Apple describe?",
        "What was NVIDIA's total revenue in its most recent fiscal year?",
        "What will Tesla's stock price be next year?",
    ]

    for q in questions:
        start = time.perf_counter()
        text, docs = answer(q, store, chain)
        elapsed = time.perf_counter() - start

        print("=" * 70)
        print("Q:", q)
        print("A:", text)
        print("Sources:")
        for i, d in enumerate(docs, start=1):
            m = d.metadata
            print(f"  [{i}] {m['ticker']} / {m['section']} / chunk {m['chunk_id']}")
        print(f"({elapsed:.1f}s)")

    store.client.close()