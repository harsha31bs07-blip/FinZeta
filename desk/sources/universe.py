"""NIFTY 50 constituents and sectors: NSE Indices Ltd's official CSV (mirror on nsearchives.nseindia.com)."""

from __future__ import annotations

import io

import pandas as pd

from . import get, now_iso

URLS = (
    "https://niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
)


def fetch_universe() -> tuple[pd.DataFrame, dict]:
    """Download the NIFTY 50 constituents and sectors, trying each mirror in turn."""
    err = None
    for url in URLS:
        try:
            df = pd.read_csv(io.StringIO(get(url).text))
            out = pd.DataFrame(
                {
                    "company": df["Symbol"].str.strip(),
                    "sector": df["Industry"].str.strip(),
                    "name": df["Company Name"].str.strip(),
                    "isin": df["ISIN Code"].str.strip(),
                }
            )
            if len(out) != 50 or out["company"].nunique() != 50 or out.eq("").any().any() or out.isna().any().any():
                raise ValueError("incomplete NIFTY 50 constituent list")
            return out, {
                "source": "NSE Indices Ltd, NIFTY 50 constituents",
                "url": url,
                "fetched_at": now_iso(),
                "rows": len(out),
            }
        except Exception as e:  # fall through to the mirror
            err = e
    raise RuntimeError(f"NIFTY 50 list unavailable: {err}")
