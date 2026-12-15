# 10-K Analyst

**An agentic RAG system over SEC 10-K filings that knows when *not* to use RAG.**

Number questions are routed to exact XBRL financial data, text questions go to hybrid retrieval with self-checking, and out-of-scope questions get an honest refusal. Everything runs locally on a 6 GB laptop GPU, with no API keys.

| | Plain RAG | 10-K Analyst (agent) |
|---|---|---|
| **Accuracy, human-verified** | 13 / 20 | **19 / 20** |
| Accuracy, automatic grader | 12 / 20 | 19 / 20 |
| Average latency | 2.1 s | 2.3 s |

*Same questions, same LLM, same embeddings, same index. The only difference is the agent's design.*

![Demo](docs/demo.png)

> ðŸŽ¥ **[Watch the 1-minute demo](LINK-TO-YOUR-VIDEO)**

---

## The problem

Ask a standard RAG chatbot *"What was Apple's net income in its latest fiscal year?"* and it searches the filing's prose for a paragraph that mentions net income, then hopes the LLM picks out the right number. In this project's evaluation, plain RAG answered:

> **Plain RAG:** "I couldn't find this in the filings."
>
> **Agent:** "Apple's net income in its latest fiscal year, which ended on September 26, 2026, was $132.18 billion."

The figure is in the filing, as a tagged number in the XBRL financial statements. RAG treats everything as text, so it misses figures like this, picks up the wrong year's number, or gets arithmetic wrong when asked for growth rates.

**This project fixes that by routing each question to the right kind of data.**

---

## How it works

```mermaid
flowchart TD
    Q([Question]) --> C{classify}
    C -->|financials| N["answer_numbers<br/>clean XBRL tables<br/>YoY % computed in Python"]
    C -->|text| S["search<br/>ticker filter + vector search<br/>+ keyword boost"]
    C -->|out_of_scope| R[refuse]
    S --> G{"grader:<br/>are these chunks relevant?"}
    G -->|yes| A["generate answer<br/>with citations"]
    G -->|no, attempts left| W[rewrite query] --> S
    G -->|"no, max attempts (2)"| A
    N --> E([Answer + sources])
    A --> E
    R --> E
```

1. **Classify.** The LLM labels the question `financials`, `text` or `out_of_scope`. Company names and the relevant financial statement are found with plain Python keyword matching, because code does that perfectly and needs no LLM.
2. **Number questions** go to `financials.py`, which turns the raw XBRL statements into a small, clean table: top-level line items only, readable units (`215.94B`), and **year-over-year change computed in Python**. The LLM only has to read a table, never do arithmetic.
3. **Text questions** go to hybrid retrieval over the filing text in Qdrant:
   - a **metadata filter** limits the search to the companies the question mentions
   - **vector search** finds passages by meaning
   - a **keyword boost** adds chunks that literally contain proper nouns from the question (e.g. *China*), which vector search tends to miss
   - a **grader** checks the results and, if they're weak, the agent **rewrites the query and retries** (at most twice)
4. **Out-of-scope questions** (predictions, stock prices, other companies) are refused with a fixed phrase, `I couldn't find this in the filings.`, which the evaluation can detect automatically.

---

## Evaluation

### Method

- **20 questions** across four categories, so it's visible *where* each system wins
- **Ground truth taken from the XBRL data**, written down before grading
- **Automatic, deterministic grading** (no LLM judge, because a 4B local model grading its own answers is unreliable):
  - *Numbers:* every expected value must appear within 1% (units normalized: `$215.94 billion` = `215.94B` = `215,940 million`)
  - *Percentages:* within 0.5 percentage points (both of Tesla's two net-income rows count as correct; see below)
  - *Text:* at least half of the required keywords present, matched at word starts so `ai` doesn't match inside "m**ai**ntain"
  - *Abstain:* the answer must contain the exact refusal phrase. **Refusing an answerable question is always a fail.**
- **Every answer was then read by hand**, and grader mistakes were corrected (details in [`eval/human_review.md`](eval/human_review.md))

### Results by category (human-verified)

| Category | Questions | Plain RAG | Agent | What it tests |
|---|---|---|---|---|
| Easy numbers | 4 | 2 | **4** | single figures (revenue, net income) |
| Hard numbers | 6 | 3 | **6** | growth %, comparisons, naming mismatches |
| Text | 6 | 4 | **5** | risks, competition, business segments |
| Should refuse | 4 | 4 | 4 | predictions, other companies, missing years |
| **Total** | **20** | **13** | **19** | |

### What the results show

- **The biggest gains are on numbers.** Plain RAG wrongly refused two simple net-income questions. The agent read them directly from XBRL.
- **Naming mismatches are handled.** Asked for Microsoft's *gross profit*, the agent found the row Microsoft labels *Gross margin*.
- **Refusals are a tie (4/4 each).** Credit goes to the grounding prompt shared by both systems, not to the agent. One question (*"What was Google's revenue?"*) was **misrouted** by the classifier, but the answer step still refused correctly. Two independent safety layers meant one mistake didn't cause a wrong answer.
- **Latency is almost the same** (+0.2 s average), because number questions skip retrieval entirely.

### Human review corrected the grader in both directions

| Q | Automatic | Human | Why |
|---|---|---|---|
| 13: NVIDIA export controls | both FAIL | both **PASS** | Both answers were correct and cited. The keyword list (`china`, `license`) was too narrow. Keywords changed afterwards to `export`, `restrict`, `gpu` for both systems. |
| 15: Amazon AWS competition | agent PASS | agent **FAIL** | The agent described *antitrust investigations*, not *market competitors*. The keyword `competit` matched "competition-related", a false positive. |

### Limitations (read before trusting the numbers)

- **20 questions is a small sample.** Each question is worth 5 percentage points.
- **Questions 1, 3, 5 and 11 were used during development**, so the agent was tuned on them. The other 16 were new.
- **The keyword grader is approximate.** That's why every answer was reviewed by hand.
- **One run, temperature 0.** Results are repeatable but not averaged over different phrasings.

---

## Design decisions

**A router and a bounded loop, not an autonomous tool-calling agent.** A 4B model choosing freely between tools in an open loop is unreliable. Here the LLM makes only small, constrained decisions (one-word classification, yes/no grading, a query rewrite), and the control flow lives in code as LangGraph edges.

**Python does the maths.** Small LLMs get arithmetic wrong surprisingly often, so growth rates are precomputed in `financials.py` and the prompt tells the model to use them.

**Separate decisions for "retry" and "refuse."** The first version let the grader veto answers outright, which caused **false abstentions**: a small model said "not relevant" to passages that partially answered the question. Now the grader only decides whether to search again, and the answer prompt, which sees the full context, decides whether to refuse.

**Hybrid retrieval was added because of a measured failure** (see the debugging story below).

**A non-thinking model.** `qwen3:4b` spends time on hidden reasoning, which cost **15.6 s** per answer. Switching to the non-thinking `Qwen3-4B-Instruct-2507` brought it to **2.8 s**, which matters because the agent makes several LLM calls per question.

**Fiscal years are stated in every answer.** "Latest 10-K" covers different periods for different companies (Apple's year ends in September, NVIDIA's in January, Tesla's in December), so comparisons across companies always name the period.

**Grounding prompt with an exact refusal phrase.** It tells the model to answer only from the provided sources, cite them inline, and use a fixed phrase when they don't contain the answer. That phrase is what makes abstention automatically measurable.

---

## Debugging story: the China question

**Symptom.** *"What risks does Tesla describe related to China?"* gave **"I couldn't find this in the filings."** But Tesla runs a factory in Shanghai.

**Diagnosis, checking each component in turn:**

| Component | Verdict |
|---|---|
| Classifier | âœ… routed to `text` |
| Ticker filter | âœ… only Tesla chunks |
| **Retrieval** | âŒ none of the top 5 chunks mentioned China |
| Grader | âœ… correctly said "not relevant" |
| Generator | âœ… correctly refused instead of inventing |

A text search showed China appears in only **4 paragraphs** of Tesla's risk factors, each mainly *about something else* (tariffs, flood zones, environmental law, privacy law). Vector search ranks chunks by their overall topic, so passages that mention China only in passing never ranked highly.

**Fix.** A **keyword boost**: proper nouns in the question are matched against the chunk text with a Qdrant full-text filter, and those chunks are merged with the vector results. The question then succeeded on the first attempt, with citations.

**Still not perfect.** The answer covered 1 of the 4 risk-factor paragraphs (plus a relevant passage from the Business section), and two small faithfulness slips were found in manual review. Documented in [`NOTES.md`](NOTES.md).

---

## Tech stack

| Component | Tool |
|---|---|
| Agent orchestration | **LangGraph** |
| LLM framework | **LangChain** (LCEL chains, prompt templates) |
| LLM | **Qwen3-4B-Instruct-2507** via **Ollama**, local, 4-bit quantized |
| Embeddings | **BAAI/bge-small-en-v1.5** (384-dim, GPU, normalized) |
| Vector database | **Qdrant** (local mode, payload filtering, full-text match) |
| SEC data | **edgartools** (10-K text sections + XBRL financial statements) |
| UI | **Streamlit** |
| Evaluation | pandas, regex-based deterministic grading, human review |

**Hardware:** RTX 3060 Laptop GPU (6 GB VRAM), 32 GB RAM, Windows 11.

---

## Project structure

```
â”œâ”€â”€ app/
â”‚   â””â”€â”€ app.py               Streamlit chat UI (route label, sources, timing)
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ config.py            all settings in one place (models, paths, chunking)
â”‚   â”œâ”€â”€ download_filings.py  fetches 10-K text sections + XBRL statements from EDGAR
â”‚   â”œâ”€â”€ build_index.py       chunks, embeds and stores text in Qdrant
â”‚   â”œâ”€â”€ rag.py               plain RAG baseline (also reused by the agent)
â”‚   â”œâ”€â”€ financials.py        turns XBRL statements into clean tables with YoY %
â”‚   â”œâ”€â”€ agent.py             the LangGraph agent
â”‚   â”œâ”€â”€ evaluate.py          runs both systems on the test set and grades them
â”‚   â”œâ”€â”€ check_keywords.py    verifies test keywords exist in the filings
â”‚   â””â”€â”€ check_gpu.py         confirms PyTorch can use the GPU
â”œâ”€â”€ eval/
â”‚   â”œâ”€â”€ testset.json         20 questions with ground truth
â”‚   â”œâ”€â”€ results.csv          every answer from both systems, with grades
â”‚   â””â”€â”€ human_review.md      manual review and grader corrections
â”œâ”€â”€ NOTES.md                 development log
â”œâ”€â”€ requirements.txt         direct dependencies
â””â”€â”€ requirements-lock.txt    exact versions of everything
```

The `data/` folder (downloaded filings and the Qdrant index) is not committed. The scripts rebuild it.

---

## Run it yourself

### Prerequisites

- Python 3.10+ (developed on 3.12)
- An NVIDIA GPU with at least ~6 GB VRAM (recommended; CPU works, just slowly)
- [Ollama](https://ollama.com/download)

### Setup

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME

python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux

python -m pip install -r requirements.txt
```

`requirements.txt` includes PyTorch's CUDA package index, so the GPU build of torch is installed. Check it with:

```bash
python src/check_gpu.py              # should print "CUDA available: True"
```

**Get the LLM:**

```bash
ollama pull qwen3:4b-instruct
```

Set `LLM_MODEL` in `src/config.py` to the exact name shown by `ollama list`.

**Identify yourself to the SEC** (required by EDGAR; no account or API key needed). Create a `.env` file in the project root:

```
EDGAR_IDENTITY="Your Name your.email@example.com"
```

### Build and run

```bash
python src/download_filings.py       # ~1 min: 5 companies' latest 10-Ks
python src/build_index.py            # chunk + embed + store in Qdrant
python src/agent.py                  # quick test with 5 sample questions
python src/evaluate.py               # full evaluation, ~5 min
streamlit run app/app.py             # chat UI at http://localhost:8501
```

Run every command from the project root, since data paths are relative to it.

**Note:** Qdrant's local mode locks its storage folder, so only one script can use the index at a time. Stop the Streamlit app before running `evaluate.py`.

---

## Future work

- **Proper hybrid search** with BM25 and rank fusion, replacing the proper-noun keyword boost
- **Structured outputs** (JSON-schema constrained decoding) for the classifier and grader, instead of parsing one-word replies
- **Segment and geography breakdowns** from XBRL (e.g. NVIDIA's China revenue), which are currently filtered out
- **A larger test set** (100+ questions, including paraphrases) to narrow the uncertainty
- **Multiple fiscal years per company**, so questions about earlier years can be answered rather than refused

---

## Data

Filings come from the SEC's public [EDGAR](https://www.sec.gov/edgar) database via [edgartools](https://github.com/dgunning/edgartools). This project is for learning and demonstration only. It is not financial advice.#   1 0 k - A n a l y s t  
 