import json
import re
import time

import pandas as pd

from agent import agent, store, rag_chain        # reuse the agent's index connection
from rag import answer as rag_answer, NOT_FOUND

TESTSET = "eval/testset.json"
RESULTS = "eval/results.csv"

# a number, optionally followed by a unit; (?![a-z]) stops "b" matching inside "by"
NUMBER = re.compile(r"(-?\d[\d,]*\.?\d*)\s*(billion|million|bn|b|m|%)?(?![a-z])", re.IGNORECASE)


def numbers_in(text):
    """Return (amounts in billions, percentages) found in the text."""
    amounts, percents = [], []
    for raw, unit in NUMBER.findall(text):
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        unit = unit.lower()
        if unit == "%":
            percents.append(value)
        elif unit in ("billion", "bn", "b"):
            amounts.append(value)
        elif unit in ("million", "m"):
            amounts.append(value / 1000)
        else:
            amounts.append(value)
    return amounts, percents


def grade(item, answer):
    abstained = NOT_FOUND.lower() in answer.lower()
    kind = item["type"]

    if kind == "abstain":
        return abstained
    if abstained:                       # refusing an answerable question is a fail
        return False

    amounts, percents = numbers_in(answer)
    if kind == "number":
        return all(any(abs(a - e) <= 0.01 * abs(e) for a in amounts) for e in item["expected"])
    if kind == "percent":
        return any(abs(abs(p) - abs(item["expected"])) <= 0.5 for p in percents)
    if kind == "text":
        found = [k for k in item["expected"]
                 if re.search(r"\b" + re.escape(k), answer, re.IGNORECASE)]
        return len(found) / len(item["expected"]) >= 0.5
    raise ValueError(f"Unknown type: {kind}")


if __name__ == "__main__":
    items = json.load(open(TESTSET, encoding="utf-8"))

    rows = []
    for item in items:
        q = item["question"]
        print("=" * 70)
        print(f"[{item['id']}] {q}")

        start = time.perf_counter()
        base_text, _ = rag_answer(q, store, rag_chain)
        base_time = time.perf_counter() - start

        start = time.perf_counter()
        agent_text = agent.invoke({"question": q})["answer"]
        agent_time = time.perf_counter() - start

        row = {
            "id": item["id"], "category": item["category"], "question": q,
            "baseline_ok": grade(item, base_text), "agent_ok": grade(item, agent_text),
            "baseline_answer": base_text, "agent_answer": agent_text,
            "baseline_s": round(base_time, 1), "agent_s": round(agent_time, 1),
        }
        print(f"   baseline: {'PASS' if row['baseline_ok'] else 'FAIL'}   "
              f"agent: {'PASS' if row['agent_ok'] else 'FAIL'}")
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS, index=False, encoding="utf-8")

    summary = df.groupby("category").agg(
        questions=("id", "count"),
        baseline=("baseline_ok", "sum"),
        agent=("agent_ok", "sum"),
    )
    summary.loc["TOTAL"] = summary.sum()

    print("\n" + "=" * 70)
    print("RESULTS (correct answers)")
    print(summary.to_string())
    print(f"\nAvg latency: baseline {df['baseline_s'].mean():.1f}s, agent {df['agent_s'].mean():.1f}s")
    print(f"Full answers saved to {RESULTS}")

    store.client.close()