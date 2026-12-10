"""Price features, a leak-free walk-forward probability model, and its calibration report.

Event forecast: P(company's return beats the index over the next H trading days).
Training rows are admitted only once their label has matured (forecast date + H <= cutoff), so no future leaks in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .schemas import Metric

MIN_TRAIN_ROWS = 200  # fewer training rows than this and the model is not fitted
MIN_CLASSES = 2  # the training labels must contain both outcomes

FEATURES = [
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "rel_20d",
    "rel_60d",
    "vol_20d",
    "vol_ratio",
    "beta_60d",
    "dd_60d",
    "dist_high_250d",
    "volume_z",
]

FORMULAS = {
    "ret_5d": "close[t]/close[t-5]-1",
    "ret_20d": "close[t]/close[t-20]-1",
    "ret_60d": "close[t]/close[t-60]-1",
    "rel_20d": "ret_20d - index ret_20d",
    "rel_60d": "ret_60d - index ret_60d",
    "vol_20d": "std(daily returns, 20d) * sqrt(252)",
    "vol_ratio": "vol_20d / vol_60d",
    "beta_60d": "cov(stock, index daily returns, 60d) / var(index, 60d)",
    "dd_60d": "close[t] / max(close, 60d) - 1",
    "dist_high_250d": "close[t] / max(close, 250d) - 1",
    "volume_z": "(mean volume 5d - mean 60d) / std 60d",
}


def wide(prices: pd.DataFrame, col: str) -> pd.DataFrame:
    """Date x company panel. Days on which nothing traded are dropped: Yahoo writes a row on some exchange holidays
    (2026-01-15: every close repeated, zero volume, no index row), and keeping it would count a holiday as a session
    in every return, window and label."""
    w = prices.pivot_table(index="date", columns="company", values=col).sort_index()
    if "volume" in prices:
        traded = prices.groupby("date")["volume"].sum()
        w = w[w.index.isin(traded.index[traded > 0])]
    return w


def index_series(close: pd.DataFrame, index_close: pd.Series | None = None) -> pd.Series:
    """Use the dataset's index if given; otherwise an equal-weight index of all companies (daily rebalanced)."""
    if index_close is not None:
        return index_close.reindex(close.index).ffill()
    r = close.pct_change().mean(axis=1).fillna(0)
    return (1 + r).cumprod()


def feature_panel(close: pd.DataFrame, volume: pd.DataFrame, idx: pd.Series) -> pd.DataFrame:
    """Build the price and volume features for each company and day."""
    r = close.pct_change()
    ir = idx.pct_change()
    feats = {
        "ret_5d": close / close.shift(5) - 1,
        "ret_20d": close / close.shift(20) - 1,
        "ret_60d": close / close.shift(60) - 1,
    }
    feats["rel_20d"] = feats["ret_20d"].sub(idx / idx.shift(20) - 1, axis=0)
    feats["rel_60d"] = feats["ret_60d"].sub(idx / idx.shift(60) - 1, axis=0)
    v20 = r.rolling(20).std() * np.sqrt(252)
    v60 = r.rolling(60).std() * np.sqrt(252)
    feats["vol_20d"] = v20
    feats["vol_ratio"] = v20 / v60
    cov = r.rolling(60).cov(ir)
    feats["beta_60d"] = cov.div(ir.rolling(60).var(), axis=0)
    feats["dd_60d"] = close / close.rolling(60).max() - 1
    feats["dist_high_250d"] = close / close.rolling(250, min_periods=60).max() - 1
    feats["volume_z"] = (volume.rolling(5).mean() - volume.rolling(60).mean()) / volume.rolling(60).std()
    panel = pd.concat({k: v.stack(future_stack=True) for k, v in feats.items()}, axis=1)
    panel.index.names = ["date", "company"]
    return panel


def labels(close: pd.DataFrame, idx: pd.Series, horizon: int) -> pd.DataFrame:
    """Label each company and day with its forward return in excess of the index."""
    fwd = close.shift(-horizon) / close - 1
    ifwd = idx.shift(-horizon) / idx - 1
    excess = fwd.sub(ifwd, axis=0)
    out = pd.concat({"excess": excess.stack(future_stack=True)}, axis=1)
    out["y"] = (out["excess"] > 0).astype(float)
    out.loc[out["excess"].isna(), "y"] = np.nan
    out.index.names = ["date", "company"]
    return out


def _model():
    """Create the standardized logistic regression pipeline."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Brier score: the mean squared error of probabilities against 0/1 outcomes."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def walk_forward(
    panel: pd.DataFrame, lab: pd.DataFrame, horizon: int, step: int = 5, min_train_dates: int = 120
) -> pd.DataFrame:
    """Out-of-sample predictions: at each forecast date t, train only on rows whose labels matured by t."""
    data = panel.join(lab).dropna(subset=FEATURES)
    dates = sorted(data.index.get_level_values("date").unique())
    rows = []
    for i in range(min_train_dates + horizon, len(dates), step):
        t = dates[i]
        train_end = dates[i - horizon]  # label of a row dated train_end matures at t
        train = data.loc[data.index.get_level_values("date") <= train_end].dropna(subset=["y"])
        test = data.xs(t, level="date", drop_level=False).dropna(subset=["y"])
        if len(train) < MIN_TRAIN_ROWS or test.empty or train["y"].nunique() < MIN_CLASSES:
            continue
        m = _model().fit(train[FEATURES], train["y"])
        p = m.predict_proba(test[FEATURES])[:, 1]
        base = float(train["y"].mean())
        rows.append(pd.DataFrame({"p_model": p, "base_rate": base, "y": test["y"].values}, index=test.index))
    out = pd.concat(rows) if rows else pd.DataFrame(columns=["p_model", "base_rate", "y"])
    out.attrs.update(horizon=horizon, step=step)
    return out


def fit_shrink(oos: pd.DataFrame, holdout_frac: float = 0.3) -> dict:
    """Pick k in p = base + k*(p_model - base) on the earlier part, then report everything on a frozen final block.
    Tuning rows whose outcome window reaches into the final block are purged, so k never sees a held-out return."""
    if oos.empty:
        return {"k": 0.0, "note": "not enough history: forecasts fall back to the base rate"}
    dates = sorted(oos.index.get_level_values("date").unique())
    cut_i = int(len(dates) * (1 - holdout_frac))
    cut = dates[cut_i]
    # Forecast dates are `step` sessions apart and each is scored `horizon` sessions later, so a row j forecast dates
    # before the cut may tune only if j * step >= horizon.
    horizon, step = int(oos.attrs.get("horizon", 0)), max(1, int(oos.attrs.get("step", 1)))
    end = cut_i - max(-(-horizon // step) - 1, 0)
    tune = oos[oos.index.get_level_values("date").isin(dates[:end])]
    hold = oos[oos.index.get_level_values("date") >= cut]
    ks = np.linspace(0, 1, 11)
    if tune.empty or tune["y"].nunique() < MIN_CLASSES:
        k = 0.0
    else:
        scores = [brier(tune["base_rate"] + k * (tune["p_model"] - tune["base_rate"]), tune["y"]) for k in ks]
        k = round(float(ks[int(np.argmin(scores))]), 2)
    p_hold = hold["base_rate"] + k * (hold["p_model"] - hold["base_rate"])
    return {
        "k": k,
        "holdout_start": str(pd.Timestamp(cut).date()),
        "purged_tuning_dates": int(cut_i - end),
        "holdout_rows": int(len(hold)),
        "holdout_dates": int(hold.index.get_level_values("date").nunique()),
        "brier_final": brier(p_hold, hold["y"]),
        "brier_model_raw": brier(hold["p_model"], hold["y"]),
        "brier_coin_0.5": brier(np.full(len(hold), 0.5), hold["y"]),
        "brier_base_rate": brier(hold["base_rate"], hold["y"]),
        "reliability": reliability(p_hold.values, hold["y"].values),
    }


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 5) -> list[dict]:
    """Bin the forecasts and report the observed hit rate in each bin."""
    edges = np.linspace(min(p.min(), 0.3), max(p.max(), 0.7), bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p <= hi)
        if m.sum():
            out.append(
                {
                    "bin": f"{lo:.2f}-{hi:.2f}",
                    "n": int(m.sum()),
                    "mean_p": round(float(p[m].mean()), 3),
                    "hit_rate": round(float(y[m].mean()), 3),
                }
            )
    return out


def base_forecasts(panel: pd.DataFrame, lab: pd.DataFrame, horizon: int, k: float) -> pd.DataFrame:
    """Probabilities for the last visible date, fitted on every matured row."""
    data = panel.join(lab)
    last = data.index.get_level_values("date").max()
    dates = sorted(data.index.get_level_values("date").unique())
    train_end = dates[-1 - horizon] if len(dates) > horizon else dates[0]
    train = data.loc[data.index.get_level_values("date") <= train_end].dropna(subset=FEATURES + ["y"])
    now = data.xs(last, level="date").dropna(subset=FEATURES)
    base = float(train["y"].mean()) if len(train) else 0.5
    if len(train) < MIN_TRAIN_ROWS or train["y"].nunique() < MIN_CLASSES:
        p = np.full(len(now), base)
    else:
        p = _model().fit(train[FEATURES], train["y"]).predict_proba(now[FEATURES])[:, 1]
    out = now[FEATURES].copy()
    out["p_model"] = p
    out["base_rate"] = base
    out["p_base"] = np.clip(base + k * (p - base), 0.05, 0.95)
    out.attrs["as_of"] = last
    return out


def metrics_for(company: str, row: pd.Series, close: pd.DataFrame, as_of: pd.Timestamp) -> list[Metric]:
    """Computed facts the agents may cite by id. Each records its formula and input window."""
    series = close[company].dropna()
    series = series[series.index <= as_of]
    out = []
    for name in FEATURES:
        if name not in row or pd.isna(row[name]):
            continue
        n = {
            "ret_5d": 5,
            "ret_20d": 20,
            "ret_60d": 60,
            "rel_20d": 20,
            "rel_60d": 60,
            "dd_60d": 60,
            "dist_high_250d": 250,
        }.get(name, 60)
        start = series.index[max(0, len(series) - n - 1)]
        out.append(
            Metric(
                metric_id=f"{company}:{name}",
                company=company,
                name=name,
                value=round(float(row[name]), 4),
                formula=FORMULAS[name],
                window=f"{n} trading days, daily closes {_d(start)} to {_d(as_of)}",
            )
        )
    return out


def _d(x) -> str:
    """Format a date-like value as an ISO calendar date."""
    return pd.Timestamp(x).strftime("%Y-%m-%d")
