import time
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama

# Part A: embedding model on the GPU
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

sentences = [
    "Apple's revenue grew 8% this year.",
    "Apple reported higher net sales compared to last year.",
    "The weather in Mumbai is humid.",
]
vectors = embedder.encode(sentences, normalize_embeddings=True)
print("Vector shape:", vectors.shape)

scores = embedder.similarity(vectors, vectors)
print("Apple vs Apple :", round(float(scores[0][1]), 3))
print("Apple vs Mumbai:", round(float(scores[0][2]), 3))

# Part B: LLM through Ollama
llm = ChatOllama(model="qwen3:4b-instruct", reasoning=False)

start = time.perf_counter()
reply = llm.invoke("In one sentence, what is a 10-K filing?")
elapsed = time.perf_counter() - start

print("LLM reply:", reply.content)
print(f"Took {elapsed:.1f} seconds")