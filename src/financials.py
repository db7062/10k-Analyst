import re

import pandas as pd

from config import RAW_DIR

DATE_COL = re.compile(r"^\d{4}-\d{2}-\d{2}")


def fmt(value):
    if pd.isna(value):
        return "-"
    a = abs(value)
    if a >= 1e9:
        return f"{value / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{value / 1e6:,.2f}M"
    return f"{value:,.2f}"


def statement_table(ticker, statement="income_statement"):
    df = pd.read_csv(RAW_DIR / ticker / f"{statement}.csv")

    # keep top-level line items only: no segment/geography breakdowns, no headers
    df = df[(df["dimension"].astype(str) == "False") & (df["abstract"].astype(str) == "False")]

    periods = sorted([c for c in df.columns if DATE_COL.match(c)], reverse=True)
    df = df.dropna(subset=periods, how="all")

    lines = [
        f"{ticker} {statement.replace('_', ' ')} (fiscal years, newest first: {', '.join(periods)})",
        "line item | " + " | ".join(periods) + " | YoY change (newest vs prior)",
    ]
    for _, row in df.iterrows():
        values = [fmt(row[p]) for p in periods]
        yoy = "-"
        if len(periods) >= 2:
            new, old = row[periods[0]], row[periods[1]]
            if pd.notna(new) and pd.notna(old) and old != 0:
                yoy = f"{(new - old) / abs(old) * 100:+.1f}%"
        lines.append(f"{row['label']} | " + " | ".join(values) + f" | {yoy}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(statement_table("NVDA"))