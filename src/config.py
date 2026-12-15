from pathlib import Path

RAW_DIR = Path("data/raw")
QDRANT_PATH = "data/qdrant"
COLLECTION = "tenk"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen3:4b-instruct"   # change to your exact name from `ollama list`

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
SECTIONS = ["business", "risk_factors", "mda"]