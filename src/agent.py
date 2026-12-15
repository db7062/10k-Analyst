import time
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from qdrant_client import models

from config import LLM_MODEL, TICKERS
from rag import load_store, build_chain, format_docs, NOT_FOUND
from financials import statement_table

MAX_ATTEMPTS = 2

llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=8192)
store = load_store()
rag_chain = build_chain()

COMPANY_NAMES = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA",
    "tesla": "TSLA", "amazon": "AMZN",
}

# What the agent remembers while answering one question
State = TypedDict("State", {
    "question": str, "route": str, "answer": str, "sources": list,
}, total=False)


# ---------- Small helpers ----------

def ask_llm(prompt):
    """Send a prompt to the LLM and return its reply as text."""
    return llm.invoke(prompt).content.strip()


def find_tickers(question):
    q = question.lower()
    return [ticker for name, ticker in COMPANY_NAMES.items() if name in q]


def pick_statement(question):
    q = question.lower()
    if "cash flow" in q or "dividend" in q or "buyback" in q:
        return "cash_flow"
    if "cash" in q or "debt" in q or "assets" in q:
        return "balance_sheet"
    return "income_statement"


# NEW: pull proper nouns like "China" or "Shanghai" out of the question
def keywords(question):
    """Proper nouns in the question (e.g. China, Shanghai), excluding our company names."""
    found = []
    for word in question.split()[1:]:          # skip the first word: it's always capitalized
        word = word.strip("?,.!\"").removesuffix("'s").removesuffix("’s")
        if word[:1].isupper() and word.lower() not in COMPANY_NAMES:
            found.append(word)
    return found


# NEW: vector search + keyword boost (simple hybrid search)
def search(query, tickers):
    """Vector search plus a keyword boost for exact terms like 'China'."""
    conditions = []
    if tickers:
        conditions.append(models.FieldCondition(
            key="metadata.ticker", match=models.MatchAny(any=tickers)))
    flt = models.Filter(must=conditions) if conditions else None

    # 1. Normal vector search (meaning)
    docs = store.similarity_search(query, k=5, filter=flt)
    seen = {d.metadata["chunk_id"] for d in docs}

    # 2. Keyword boost: chunks that literally contain the question's proper nouns
    for word in keywords(query):
        keyword_filter = models.Filter(must=conditions + [
            models.FieldCondition(key="page_content", match=models.MatchText(text=word))])
        for d in store.similarity_search(query, k=3, filter=keyword_filter):
            if d.metadata["chunk_id"] not in seen:
                docs.append(d)
                seen.add(d.metadata["chunk_id"])

    print(f"      keywords: {keywords(query)} -> {len(docs)} chunks")
    return docs


def format_sources(docs):
    return [f"{d.metadata['ticker']} / {d.metadata['section']} / chunk {d.metadata['chunk_id']}"
            for d in docs]


def is_relevant(question, docs):
    reply = ask_llm(f"""Do any of these excerpts contain information related to the question, even partially?

Excerpts:
{format_docs(docs)}

Question: {question}
Reply with one word: yes or no.""")
    return reply.lower().startswith("yes")


def better_query(question, old_query):
    reply = ask_llm(f"""This search over 10-K filings found nothing useful: "{old_query}"
Write a better search query for the question below. Include the company name and
specific terms a 10-K would use. Under 15 words. Reply with only the query.

Question: {question}""")
    return reply.strip('"')


# ---------- Node 1: decide the path ----------

def classify(state):
    print("   -> classify")
    reply = ask_llm(f"""Classify this question about the 10-K filings of Apple, Microsoft, NVIDIA, Tesla and Amazon.

financials   = asks for a number from the financial statements (revenue, profit, EPS,
               cash, debt, growth, or comparing numbers)
text         = asks about risks, strategy, the business, products, competition, or why something changed
out_of_scope = predictions, stock prices, opinions, advice, or other companies

Question: {state["question"]}
Reply with one word: financials, text, or out_of_scope.""")

    reply = reply.lower().replace(" ", "_")
    if "out_of_scope" in reply:
        route = "out_of_scope"
    elif "financials" in reply:
        route = "financials"
    else:
        route = "text"
    print(f"      route = {route}")
    return {"route": route}


# ---------- Node 2: number questions ----------

def answer_numbers(state):
    print("   -> answer_numbers")
    question = state["question"]
    tickers = find_tickers(question) or TICKERS
    statement = pick_statement(question)
    tables = "\n\n".join(statement_table(t, statement) for t in tickers)

    answer = ask_llm(f"""Answer the question using ONLY these financial tables from 10-K filings.
Values are US dollars (B = billions, M = millions). Columns are fiscal years, newest first.
The YoY column is already calculated: use it, do not do your own maths.
Mention the fiscal year end date for each number.
If the tables don't have the answer, reply exactly: {NOT_FOUND}

{tables}

Question: {question}""")

    return {"answer": answer, "sources": [f"{t} {statement} (XBRL)" for t in tickers]}


# ---------- Node 3: text questions (search, check, retry) ----------

def answer_text(state):
    print("   -> answer_text")
    question = state["question"]
    tickers = find_tickers(question)
    query = question

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"      attempt {attempt}: searching '{query}'")
        docs = search(query, tickers)

        if is_relevant(question, docs):
            answer = rag_chain.invoke({"context": format_docs(docs), "question": question})
            return {"answer": answer, "sources": format_sources(docs)}

        print("      not relevant, rewriting query")
        query = better_query(question, query)

    # The grader only decides retries; the answer prompt decides whether to refuse
    print("      grader never said yes; answering from last results (prompt can still refuse)")
    answer = rag_chain.invoke({"context": format_docs(docs), "question": question})
    return {"answer": answer, "sources": format_sources(docs)}


# ---------- Node 4: refuse ----------

def refuse(state):
    print("   -> refuse")
    return {"answer": NOT_FOUND, "sources": []}


# ---------- Connect the nodes ----------

graph = StateGraph(State)
graph.add_node("classify", classify)
graph.add_node("answer_numbers", answer_numbers)
graph.add_node("answer_text", answer_text)
graph.add_node("refuse", refuse)

graph.add_edge(START, "classify")
graph.add_conditional_edges(
    "classify",
    lambda state: state["route"],          # read the route chosen by classify...
    {"financials": "answer_numbers",       # ...and go to the matching node
     "text": "answer_text",
     "out_of_scope": "refuse"},
)
graph.add_edge("answer_numbers", END)
graph.add_edge("answer_text", END)
graph.add_edge("refuse", END)

agent = graph.compile()


if __name__ == "__main__":
    questions = [
        "What was NVIDIA's total revenue in its most recent fiscal year?",
        "By what percentage did Microsoft's revenue grow in its latest fiscal year?",
        "Which had higher net income, Apple or Amazon?",
        "What risks does Tesla describe related to China?",
        "What will Tesla's stock price be next year?",
    ]
    for q in questions:
        print("=" * 70)
        print("Q:", q)
        start = time.perf_counter()
        result = agent.invoke({"question": q})
        print("A:", result["answer"])
        print("Sources:", result.get("sources"))
        print(f"({time.perf_counter() - start:.1f}s)")

    store.client.close()