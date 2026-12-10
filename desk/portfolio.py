"""Risk-managed paper portfolio. Long-only with cash; limits per name and per sector, a cash floor and a
drawdown brake. Paper trades only: nothing here connects to a broker."""

from __future__ import annotations

import numpy as np
import pandas as pd

LIMITS = {
    "max_name": 0.10,
    "max_sector": 0.25,
    "min_cash": 0.10,
    "min_edge": 0.02,
    "dd_brake": 0.08,
    "brake_scale": 0.5,
    "vol_floor": 0.10,
}


def _water_fill(raw: pd.Series, sector: pd.Series, budget: float, lim: dict) -> pd.Series:
    """Spread `budget` in proportion to raw scores without breaking name or sector caps; excess stays in cash."""
    w = pd.Series(0.0, index=raw.index)
    free = raw[raw > 0].copy()
    remaining = budget
    for _ in range(100):
        if free.empty or remaining <= 1e-9:
            break
        add = free / free.sum() * remaining
        trial = w.add(add, fill_value=0)
        over_name = (trial - lim["max_name"]).clip(lower=0)
        trial = trial - over_name
        sec_tot = trial.groupby(sector.reindex(trial.index)).sum()
        scale = (lim["max_sector"] / sec_tot).clip(upper=1.0)
        trial = trial * sector.reindex(trial.index).map(scale).fillna(1.0)
        remaining = budget - trial.sum()
        w = trial
        capped_names = set(w.index[w >= lim["max_name"] - 1e-9])
        full_sectors = set(scale.index[scale < 1.0]) | set(sec_tot.index[sec_tot >= lim["max_sector"] - 1e-9])
        free = free[[c for c in free.index if c not in capped_names and sector.get(c) not in full_sectors]]
    return w[w > 1e-6]


def build(p: pd.Series, vol: pd.Series, sector: pd.Series, lim: dict | None = None, scale: float = 1.0) -> pd.Series:
    """Weights from calibrated probabilities: score = (p - 0.5 - min_edge) / vol, long-only."""
    lim = {**LIMITS, **(lim or {})}
    edge = (p - 0.5 - lim["min_edge"]).clip(lower=0)
    raw = edge / vol.clip(lower=lim["vol_floor"])
    raw = raw[raw > 0]
    if raw.empty:
        return pd.Series(dtype=float)
    return _water_fill(raw, sector, (1 - lim["min_cash"]) * scale, lim)


def equal_weight(names: list[str], sector: pd.Series, lim: dict | None = None) -> pd.Series:
    """Equal weights within the name and sector caps, keeping the minimum cash."""
    lim = {**LIMITS, **(lim or {})}
    raw = pd.Series(1.0, index=names)
    return _water_fill(raw, sector, 1 - lim["min_cash"], lim)


def inverse_vol(vol: pd.Series, sector: pd.Series, lim: dict | None = None) -> pd.Series:
    """Inverse-volatility weights within the name and sector caps, keeping the minimum cash."""
    lim = {**LIMITS, **(lim or {})}
    return _water_fill(1 / vol.clip(lower=lim["vol_floor"]), sector, 1 - lim["min_cash"], lim)


def stress(
    w: pd.Series, beta: pd.Series, sector: pd.Series, rate_sens: dict[str, float], *, rate_direction: str = "hike"
) -> list[dict]:
    """Instant P&L of the portfolio under simple shocks (fractions of portfolio value)."""
    if w.empty:
        return []
    b = beta.reindex(w.index).fillna(1.0)
    sec = sector.reindex(w.index)
    by_sector = w.groupby(sec).sum()
    top_sector = by_sector.idxmax()
    return [
        {
            "scenario": "Market falls 10%",
            "pnl": round(float((w * b).sum() * -0.10), 4),
            "how": "each holding moves beta x -10%",
        },
        {
            "scenario": f"RBI rate {rate_direction}",
            "pnl": round(float(sum(w[c] * rate_sens.get(sec[c], 0.0) for c in w.index)), 4),
            "how": f"sector reactions to past rate {rate_direction}s in the dataset",
        },
        {"scenario": "Largest holding falls 25%", "pnl": round(float(w.max() * -0.25), 4), "how": f"{w.idxmax()} -25%"},
        {
            "scenario": f"Sector {top_sector} falls 15%",
            "pnl": round(float(by_sector.max() * -0.15), 4),
            "how": "largest sector exposure -15%",
        },
    ]


def checks(w: pd.Series, sector: pd.Series, lim: dict | None = None) -> dict:
    """Report the largest name and sector weights and the cash level against the limits."""
    lim = {**LIMITS, **(lim or {})}
    sec = w.groupby(sector.reindex(w.index)).sum() if not w.empty else pd.Series(dtype=float)
    return {
        "max_name": round(float(w.max()), 4) if not w.empty else 0.0,
        "max_name_limit": lim["max_name"],
        "max_sector": round(float(sec.max()), 4) if not sec.empty else 0.0,
        "max_sector_limit": lim["max_sector"],
        "cash": round(float(1 - w.sum()), 4),
        "min_cash": lim["min_cash"],
        "ok": bool(
            w.empty
            or (
                w.max() <= lim["max_name"] + 1e-6
                and sec.max() <= lim["max_sector"] + 1e-6
                and 1 - w.sum() >= lim["min_cash"] - 1e-6
            )
        ),
    }


def _brake_scale(drawdown: float, scale: float, lim: dict) -> float:
    """Apply the drawdown brake or release threshold to the portfolio scale."""
    if drawdown <= -lim["dd_brake"] + 1e-12:
        return lim["brake_scale"]
    if drawdown > -lim["dd_brake"] / 2:
        return 1.0
    return scale


def backtest(
    close: pd.DataFrame,
    oos: pd.DataFrame,
    panel: pd.DataFrame,
    sector: pd.Series,
    idx: pd.Series,
    k: float,
    lim: dict | None = None,
    *,
    holdout_start: str | None = None,
) -> dict:
    """Weekly rebalance on out-of-sample probabilities. Weights set at date t earn returns from t+1.
    Start with fresh capital when k is frozen, and carry the closing brake state into the live rebalance."""
    lim = {**LIMITS, **(lim or {})}
    if oos.empty:
        return {"note": "not enough history for a backtest"}
    rets = close.pct_change().fillna(0)
    reb_dates = sorted(oos.index.get_level_values("date").unique())
    if holdout_start is not None:
        freeze = pd.Timestamp(holdout_start)
        reb_dates = [t for t in reb_dates if t >= freeze]
    if len(reb_dates) < 3:
        return {"note": "not enough history for a backtest"}
    days = rets.index[(rets.index > reb_dates[0]) & (rets.index <= reb_dates[-1] + pd.Timedelta(days=10))]
    if days.empty:
        return {"note": "not enough history for a backtest"}
    strategies = {"probability tilt (ours)": {}, "capped equal weight": {}, "capped inverse volatility": {}}
    for t in reb_dates:
        o = oos.xs(t, level="date")
        p = o["base_rate"] + k * (o["p_model"] - o["base_rate"])
        vol = panel.xs(t, level="date")["vol_20d"].reindex(p.index).fillna(0.3)
        strategies["probability tilt (ours)"][t] = build(p, vol, sector, lim)
        strategies["capped equal weight"][t] = equal_weight(list(p.index), sector, lim)
        strategies["capped inverse volatility"][t] = inverse_vol(vol, sector, lim)
    out = {"period_start": str(reb_dates[0].date()), "period_end": str(days[-1].date())}
    for name, book in strategies.items():
        value, peak, scale, curve = 1.0, 1.0, 1.0, [(reb_dates[0], 1.0)]
        current = pd.Series(dtype=float)
        held_t = None
        brake_days = 0
        uses_brake = name.startswith("probability")
        for d in days:
            prior = [t for t in reb_dates if t < d]
            if prior and prior[-1] != held_t:
                if uses_brake:
                    scale = _brake_scale(value / peak - 1, scale, lim)
                current = book[prior[-1]] * scale
                held_t = prior[-1]
            r = float((current * rets.loc[d].reindex(current.index).fillna(0)).sum()) if not current.empty else 0.0
            value *= 1 + r
            peak = max(peak, value)
            brake_days += scale < 1
            curve.append((d, value))
        s = pd.Series(dict(curve))
        dr = s.pct_change().dropna()
        sharpe = float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else 0.0
        out[name] = {
            "total_return": round(float(s.iloc[-1] - 1), 4),
            "sharpe": round(sharpe, 2),
            "max_drawdown": round(float((s / s.cummax() - 1).min()), 4),
            "days": int(len(days)),
            "brake_days": int(brake_days),
        }
        if uses_brake:
            drawdown = value / peak - 1
            out["brake"] = {"drawdown": round(drawdown, 4), "exposure_scale": _brake_scale(drawdown, scale, lim)}
    ix = idx.reindex(days.insert(0, reb_dates[0])).dropna()
    if len(ix) > 1:
        ir = ix.pct_change().dropna()
        out["index (benchmark)"] = {
            "total_return": round(float(ix.iloc[-1] / ix.iloc[0] - 1), 4),
            "sharpe": round(float(ir.mean() / ir.std() * np.sqrt(252)), 2) if ir.std() > 0 else 0.0,
            "max_drawdown": round(float((ix / ix.cummax() - 1).min()), 4),
            "days": int(len(ir)),
        }
    return out


def rate_sensitivity(
    close: pd.DataFrame, sector: pd.Series, idx: pd.Series, dates: list, days: int = 5
) -> tuple[dict[str, float], int]:
    """Average sector excess returns from the pre-decision close over `days` sessions, counting day 0.

    Also return the number of decisions with a usable window.
    """
    res: dict[str, list[float]] = {}
    events = 0
    for date in dates:
        pos = int(close.index.searchsorted(pd.Timestamp(date)))  # first trading day on/after the decision
        if pos < 1 or pos + days - 1 >= len(close.index):
            continue
        t0, t1 = close.index[pos - 1], close.index[pos + days - 1]  # last close before it -> `days` sessions later
        ex = (close.loc[t1] / close.loc[t0] - 1) - (idx.loc[t1] / idx.loc[t0] - 1)
        usable = ex[np.isfinite(ex)].groupby(sector).mean()
        events += int(not usable.empty)
        for sec, v in usable.items():
            res.setdefault(sec, []).append(float(v))
    return {s: round(float(np.mean(v)), 4) for s, v in res.items()}, events


def rate_scenario(
    p: pd.Series,
    excess: pd.Series,
    vol: pd.Series,
    sector: pd.Series,
    reaction: dict[str, float],
    scale: float,
    *,
    shrink: float = 1.0,
    cap: float = 0.10,
) -> tuple[pd.Series, pd.Series]:
    """Shift matured returns, apply the change in win frequency, and build a separate braked book.

    The change is multiplied by `shrink` (few past events give a noisy reaction) and capped at `cap` per company.
    """
    excess = excess[np.isfinite(excess)]
    moves = excess.index.get_level_values("company").map(sector).map(reaction).fillna(0.0)
    win_change = ((excess + moves > 0).astype(int) - (excess > 0).astype(int)).groupby(level="company").mean()
    win_change = (win_change * shrink).clip(-cap, cap)
    p_after = (p + win_change.reindex(p.index, fill_value=0.0)).clip(0.01, 0.99)
    return p_after, build(p_after, vol, sector) * scale
