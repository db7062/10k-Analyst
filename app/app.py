import sys
import time
from pathlib import Path

import streamlit as st

# let this file import from the src/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

st.set_page_config(page_title="10-K Analyst", page_icon="📊")


@st.cache_resource(show_spinner="Loading models and index...")
def load_agent():
    from agent import agent
    return agent


agent = load_agent()

EXAMPLES = [
    "Which had higher revenue, Microsoft or Apple?",
    "By what percent did Tesla's net income change in its latest fiscal year?",
    "What risks does Tesla describe related to China?",
    "What does NVIDIA say about U.S. export controls?",
    "Should I buy NVIDIA stock right now?",
]

ROUTE_LABELS = {
    "financials": "📊 Exact figures from XBRL",
    "text": "📄 Searched filing text",
    "out_of_scope": "🚫 Out of scope",
}

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("10-K Analyst")
    st.write("Ask about the latest 10-K filings of Apple, Microsoft, NVIDIA, Tesla and Amazon.")

    st.subheader("Try an example")
    for example in EXAMPLES:
        if st.button(example):
            st.session_state.pending = example

    st.divider()
    st.metric("Accuracy (human-verified)", "19 / 20", "+6 vs plain RAG (13 / 20)")
    if st.button("Clear chat"):
        st.session_state.messages = []


def show(msg):
    """Draw one message, plus route, timing and sources for assistant replies."""
    st.markdown(msg["content"].replace("$", "\\$"))
    if msg["role"] == "assistant":
        label = ROUTE_LABELS.get(msg["route"], msg["route"])
        st.caption(f"{label} · {msg['seconds']:.1f}s")
        if msg["sources"]:
            with st.expander("Sources"):
                for source in msg["sources"]:
                    st.write(f"- {source}")


# ---------- Chat ----------
st.title("10-K Analyst")
st.caption("An agent that routes numeric questions to exact XBRL figures and text questions to RAG.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        show(msg)

question = st.chat_input("Ask about revenue, growth, risks...") or st.session_state.pop("pending", None)

if question:
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        show(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start = time.perf_counter()
            result = agent.invoke({"question": question})
            seconds = time.perf_counter() - start
        reply = {
            "role": "assistant",
            "content": result["answer"],
            "route": result.get("route", ""),
            "sources": result.get("sources", []),
            "seconds": seconds,
        }
        show(reply)
    st.session_state.messages.append(reply)