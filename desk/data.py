"""Loads a market in the desk's canonical layout (see README "Data layout"):

companies.csv   company, sector
prices.csv      date, company, close, volume   (open/high/low optional)
index.csv       date, close                     (optional; otherwise an equal-weight index is built)
documents.jsonl one Document per line: doc_id, kind, date, company, source, author, title, text, meta
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .schemas import Document


@dataclass
class Market:
    """Companies, prices, index and documents loaded from a data folder."""

    companies: pd.DataFrame
    prices: pd.DataFrame
    index: pd.Series | None
    docs: list[Document]

    @property
    def names(self) -> dict[str, str]:
        """Full company name of each code, the code itself when the file has none."""
        if "name" not in self.companies:
            return {c: c for c in self.companies["company"]}
        return (
            self.companies.set_index("company")["name"]
            .fillna(self.companies.set_index("company").index.to_series())
            .to_dict()
        )

    @property
    def sector(self) -> pd.Series:
        """Sector of each company, 'Unknown' when it is missing."""
        return self.companies.set_index("company")["sector"].fillna("Unknown")


def load(path: str | Path) -> Market:
    """Load a market snapshot (companies, prices, index, documents) from a data folder."""
    path = Path(path)
    companies = pd.read_csv(path / "companies.csv", dtype=str)
    if "sector" not in companies:
        companies["sector"] = "Unknown"
    prices = pd.read_csv(_first(path, "prices.csv"), parse_dates=["date"])
    prices["company"] = prices["company"].astype(str)
    index = None
    if _first(path, "index.csv", required=False):
        ix = pd.read_csv(_first(path, "index.csv"), parse_dates=["date"])
        index = ix.set_index("date")["close"].sort_index()
    docs, seen = [], set()
    # one file per source (documents-nse.jsonl.gz, documents-news.jsonl.gz, ...) so each can be refreshed alone
    files = sorted(path.glob("documents*.jsonl")) + sorted(path.glob("documents*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(path / "documents.jsonl")
    for docs_path in files:
        opener = gzip.open if docs_path.suffix == ".gz" else open
        with opener(docs_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = Document.model_validate(json.loads(line))
                    if d.doc_id not in seen:
                        seen.add(d.doc_id)
                        docs.append(d)
    return Market(companies=companies, prices=prices, index=index, docs=docs)


def _first(path: Path, name: str, required: bool = True) -> Path | None:
    """Accept either name or name.gz (snapshots are stored compressed to keep the repo small)."""
    for cand in (path / name, path / (name + ".gz")):
        if cand.exists():
            return cand
    if required:
        raise FileNotFoundError(path / name)
    return None
