import json
import re
from pathlib import Path

NAMES = {"apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA",
         "tesla": "TSLA", "amazon": "AMZN"}

items = json.load(open("eval/testset.json", encoding="utf-8"))

for item in items:
    if item["type"] != "text":
        continue

    question = item["question"].lower()
    ticker = next(t for name, t in NAMES.items() if name in question)

    files = Path("data/raw", ticker).glob("*.txt")
    text = " ".join(f.read_text(encoding="utf-8") for f in files)

    counts = {}
    for keyword in item["expected"]:
        pattern = r"\b" + re.escape(keyword)
        counts[keyword] = len(re.findall(pattern, text, re.IGNORECASE))

    print(f"[{item['id']}] {ticker}: {counts}")