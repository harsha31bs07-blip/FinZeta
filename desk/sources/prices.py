"""Daily prices for the NIFTY 50 stocks and the NIFTY 50 index from Yahoo Finance via yfinance.

yfinance's README says the Yahoo API is for personal use and the library for research and education; FinZeta is a
research demo and does not redistribute the data as a dataset. Close is split/bonus-adjusted but not
dividend-adjusted, which matches the price index ^NSEI, so "beats the index" is a like-for-like price return."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import yfinance as yf

from . import IST, now_iso

INDEXES = {"^NSEI": "NIFTY 50", "^NSEBANK": "NIFTY Bank", "^INDIAVIX": "India VIX"}
# Splits/bonuses Yahoo left unadjusted, confirmed by hand: symbol -> (first session on the new scale, ratio).
# TRENT: Yahoo's closes before 2026-01-01 sit on a 1.5x higher scale (a 1.49x step on a quiet session with no market
# news); NSE lists a 2026 bonus announcement (nse-106596995). Any other break is kept and logged, never rescaled.
CONFIRMED_SPLITS = {"TRENT": ("2026-01-01", 1.5)}
# Yahoo carries the pre-demerger Tata Motors series under TMPV; the 2025-10-14 -40% is the demerger price reset, not a
# market move, so the series starts at the first post-demerger close.
DEMERGER_START = {"TMPV": "2025-10-14"}


def repair_breaks(stocks: pd.DataFrame, confirmed: dict | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Remove corporate-action discontinuities that would turn into fake 20-day returns. Only confirmed actions are
    repaired: a listed split whose date and ratio (within 4%) match is rescaled (earlier prices divided by the ratio),
    and a demerger restarts the series. Every other one-day move over 25% (Adani Feb 2023: -28%, -27%) is kept as a
    real move and logged, so a genuine crash that happens to look like 3:2 is never rewritten."""
    confirmed = CONFIRMED_SPLITS if confirmed is None else confirmed
    notes, parts = [], []
    for company, group in stocks.groupby("company", sort=False):
        g = (
            group.sort_values("date")
            .reset_index(drop=True)
            .astype({"close": float, "adj_close": float, "volume": float})
        )
        if company in DEMERGER_START:
            start = pd.Timestamp(DEMERGER_START[company])
            notes.append(
                {
                    "company": company,
                    "rule": "demerger",
                    "series_starts": str(start.date()),
                    "rows_dropped": int((g["date"] < start).sum()),
                }
            )
            g = g[g["date"] >= start].reset_index(drop=True)
        r = g["close"].pct_change()
        for i in r.index[r.abs() > 0.25]:
            ratio = g["close"][i - 1] / g["close"][i]
            when, s = confirmed.get(company, (None, None))
            if when is None or g["date"][i] != pd.Timestamp(when) or abs(ratio / s - 1) >= 0.04:
                notes.append(
                    {
                        "company": company,
                        "rule": "kept: no confirmed corporate action",
                        "date": str(g["date"][i].date()),
                        "observed_ratio": round(float(ratio), 4),
                    }
                )
                continue
            for col in ("close", "adj_close"):
                g.loc[: i - 1, col] = g.loc[: i - 1, col] / s
            g.loc[: i - 1, "volume"] = g.loc[: i - 1, "volume"] * s
            notes.append(
                {
                    "company": company,
                    "rule": f"split {s}:1 left unadjusted by Yahoo",
                    "date": str(g["date"][i].date()),
                    "observed_ratio": round(float(ratio), 4),
                }
            )
        parts.append(g)
    return pd.concat(parts, ignore_index=True), notes


def fetch_prices(symbols: list[str], period: str = "5y") -> tuple[pd.DataFrame, pd.Series, dict]:
    """Download daily prices for the companies and the indexes."""
    tickers = [s + ".NS" for s in symbols] + list(INDEXES)
    raw = yf.download(tickers, period=period, auto_adjust=False, threads=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data (blocked or offline)")
    parts = []
    for field, col in (("Close", "close"), ("Adj Close", "adj_close"), ("Volume", "volume")):
        w = raw[field].rename_axis("date").reset_index().melt(id_vars="date", var_name="ticker", value_name=col)
        parts.append(w.set_index(["date", "ticker"]))
    long = pd.concat(parts, axis=1).dropna(subset=["close"]).reset_index()
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None).dt.normalize()
    now = dt.datetime.now(IST)
    provisional = None
    if now.hour * 60 + now.minute < 15 * 60 + 45:  # NSE closes 15:30 IST: today's bar is still forming
        provisional = pd.Timestamp(now.date())
        long = long[long["date"] < provisional]
    is_index = long["ticker"].str.startswith("^")
    stocks = long[~is_index].assign(company=lambda d: d["ticker"].str[:-3])
    stocks = stocks[["date", "company", "close", "adj_close", "volume"]].sort_values(["company", "date"])
    stocks, adjustments = repair_breaks(stocks) if not stocks.empty else (stocks, [])
    nifty = long[long["ticker"] == "^NSEI"].set_index("date")["close"].sort_index().rename("close")
    missing = sorted(set(symbols) - set(stocks["company"]))
    if nifty.empty:
        missing.append("NIFTY 50 (^NSEI)")
    if missing:
        raise RuntimeError(f"price download missing closing prices for {', '.join(missing)}")
    meta = {
        "source": "Yahoo Finance via yfinance " + yf.__version__,
        "period": period,
        "fetched_at": now_iso(),
        "rows": int(len(stocks)),
        "companies": int(stocks["company"].nunique()),
        "first_date": str(stocks["date"].min().date()),
        "last_date": str(stocks["date"].max().date()),
        "provisional_bar_dropped": str(provisional.date()) if provisional is not None else None,
        "adjustments": adjustments,
        "missing": missing,
    }
    return stocks, nifty, meta
