import os
import json
from pathlib import Path

from dotenv import load_dotenv
from edgar import Company, set_identity

load_dotenv()
set_identity(os.getenv("EDGAR_IDENTITY"))

TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]
DATA_DIR = Path("data/raw")

# our name -> (attribute names to try, official Item fallback)
SECTIONS = {
    "business": (["business", "business_description"], "Item 1"),
    "risk_factors": (["risk_factors"], "Item 1A"),
    "mda": (["management_discussion", "mda"], "Item 7"),
}


def get_section(tenk, attr_names, item_key):
    for attr in attr_names:
        text = getattr(tenk, attr, None)
        if text:
            return str(text)
    try:
        text = tenk[item_key]
        if text:
            return str(text)
    except Exception:
        pass
    return None


for ticker in TICKERS:
    print(f"Downloading {ticker}...")
    out_dir = DATA_DIR / ticker
    out_dir.mkdir(parents=True, exist_ok=True)

    filings = Company(ticker).get_filings(form="10-K")
    filing = next(f for f in filings if f.form == "10-K")
    print(f"  using {filing.form} filed {filing.filing_date}")
    tenk = filing.obj()

    # 1. Text sections -> for RAG
    for name, (attr_names, item_key) in SECTIONS.items():
        text = get_section(tenk, attr_names, item_key)
        if text:
            (out_dir / f"{name}.txt").write_text(text, encoding="utf-8")
            print(f"  {name}: {len(text):,} characters")
        else:
            print(f"  {name}: MISSING")

    # 2. Financial statements (XBRL) -> for the numbers tool
    statements = {
        "income_statement": tenk.financials.income_statement(),
        "balance_sheet": tenk.financials.balance_sheet(),
        "cash_flow": tenk.financials.cash_flow_statement(),
    }
    for name, statement in statements.items():
        if statement is None:
            print(f"  {name}: MISSING")
            continue
        statement.to_dataframe().to_csv(out_dir / f"{name}.csv")
        print(f"  {name}: saved")

    # 3. Metadata
    meta = {
        "ticker": ticker,
        "company": str(filing.company),
        "form": filing.form,
        "filing_date": str(filing.filing_date),
        "period_of_report": str(getattr(filing, "period_of_report", "")),
        "accession_no": str(filing.accession_no),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  saved to {out_dir}")

print("Done.")