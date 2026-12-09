"""Loads a market in the desk's canonical layout (see README "Data layout"):

  companies.csv   company, sector
  prices.csv      date, company, close, volume   (open/high/low optional)
  index.csv       date, close                     (optional; otherwise an equal-weight index is built)
  documents.jsonl one Document per line: doc_id, kind, date, company, source, author, title, text, meta
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .schemas import Document


@dataclass
class Market:
    companies: pd.DataFrame
    prices: pd.DataFrame
    index: pd.Series | None
    docs: list[Document]

    @property
    def sector(self) -> pd.Series:
        return self.companies.set_index("company")["sector"].fillna("Unknown")


def load(path: str | Path) -> Market:
    path = Path(path)
    companies = pd.read_csv(path / "companies.csv", dtype=str)
    if "sector" not in companies:
        companies["sector"] = "Unknown"
    prices = pd.read_csv(path / "prices.csv", parse_dates=["date"])
    prices["company"] = prices["company"].astype(str)
    index = None
    if (path / "index.csv").exists():
        ix = pd.read_csv(path / "index.csv", parse_dates=["date"])
        index = ix.set_index("date")["close"].sort_index()
    docs = []
    with open(path / "documents.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(Document.model_validate(json.loads(line)))
    return Market(companies=companies, prices=prices, index=index, docs=docs)
