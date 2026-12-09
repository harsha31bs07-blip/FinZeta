"""Citation binding (direction, topic, units), holiday rows and the purged calibration split."""

import datetime as dt

import numpy as np
import pandas as pd

from desk import guard, quant
from desk.schemas import Citation, Claim, Document, Kind, Metric
from desk.store import Store
from desk.verify import check_claim


def _one(text, company="S01"):
    doc = Document(
        doc_id="F1", kind=Kind.FILING, date=dt.date(2026, 12, 1), company=company, source="exchange", text=text
    )
    store = Store([doc])
    return store, guard.screen([doc]), store.by_doc["F1"][0]


def test_claim_must_match_the_quote_direction_and_topic():
    store, s, pid = _one(
        "Net income fell by 10% in the quarter. The board declared an interim dividend of 5 per share."
    )
    cite = [Citation(doc_id="F1", passage_id=pid, quote="Net income fell by 10% in the quarter")]
    assert check_claim(Claim(company="S01", text="Net income fell 10%.", citations=cite), store, s).verified
    flipped = check_claim(Claim(company="S01", text="Net income rose by +10%.", citations=cite), store, s)
    assert not flipped.verified and "opposite" in flipped.failure
    unrelated = check_claim(
        Claim(company="S01", text="The company raised its dividend by 10%.", citations=cite), store, s
    )
    assert not unrelated.verified and "do not mention" in unrelated.failure


def test_metric_numbers_keep_their_units_and_sign():
    store, s, _ = _one("Quarterly results were approved by the board.")
    beta = Metric(
        metric_id="S01:beta_60d",
        company="S01",
        name="beta_60d",
        value=1.2,
        formula="cov/var",
        window="60 trading days, daily closes 2026-09-10 to 2026-12-09",
    )
    ret = Metric(
        metric_id="S01:ret_20d",
        company="S01",
        name="ret_20d",
        value=-0.052,
        formula="close/close.shift(20)-1",
        window="20 trading days, daily closes 2026-11-10 to 2026-12-09",
    )
    ms = {m.metric_id: m for m in (beta, ret)}

    def check(text, m):
        return check_claim(Claim(company="S01", text=text, metric_ids=[m.metric_id]), store, s, ms)

    assert check("The 60-day beta is 1.2.", beta).verified
    assert not check("Beta is 120.", beta).verified  # 1.2 is not a percentage
    assert not check("Beta is 60.", beta).verified  # the window length is not a value
    assert check("The stock fell 5.2% over 20 trading days to 2026-12-09.", ret).verified
    assert "opposite" in check("The stock rose 5.2% over 20 trading days.", ret).failure


def test_holiday_rows_are_not_sessions():
    rows = [
        ("2026-01-14", "A", 10.0, 5.0),
        ("2026-01-15", "A", 10.0, 0.0),
        ("2026-01-16", "A", 11.0, 7.0),
        ("2026-01-14", "B", 20.0, 3.0),
        ("2026-01-15", "B", 20.0, 0.0),
        ("2026-01-16", "B", 19.0, 2.0),
    ]
    prices = pd.DataFrame(rows, columns=["date", "company", "close", "volume"])
    prices["date"] = pd.to_datetime(prices["date"])
    assert [str(d.date()) for d in quant.wide(prices, "close").index] == ["2026-01-14", "2026-01-16"]


def test_calibration_tuning_is_purged_before_the_holdout():
    dates = pd.bdate_range("2025-01-01", periods=200)[::5]  # forecast dates 5 sessions apart
    idx = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "company"])
    rng = np.random.default_rng(0)
    oos = pd.DataFrame(
        {"p_model": rng.uniform(0.3, 0.7, len(idx)), "base_rate": 0.5, "y": rng.integers(0, 2, len(idx))}, index=idx
    )
    oos.attrs.update(horizon=20, step=5)
    out = quant.fit_shrink(oos)
    assert out["purged_tuning_dates"] == 3  # forecasts 5, 10 and 15 sessions before the cut see held-out returns
    assert out["holdout_start"] == str(dates[int(len(dates) * 0.7)].date())
