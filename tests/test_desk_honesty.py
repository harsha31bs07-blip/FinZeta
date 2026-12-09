import datetime as dt

import pandas as pd
import pytest

from desk import agents, portfolio
from desk.llm import LLM
from desk.pipeline import Desk
from desk.schemas import Citation, Claim, DocStatus, Document, Kind, Metric, Screening

from .synthetic import fake_llm, market


@pytest.mark.parametrize(
    "case, materiality, cap, reason",
    [
        ("official", 2, 0.30, "tier-1"),
        ("official", 1, 0.15, "materiality 1"),
        ("two publishers", 2, 0.30, "independently corroborated"),
        ("two publishers", 1, 0.15, "materiality 1"),
        ("same publisher", 2, 0.15, "lacks independent corroboration"),
        ("same origin", 2, 0.15, "lacks independent corroboration"),
        ("lone news", 2, 0.15, "lacks independent corroboration"),
        ("different event", 2, 0.15, "lacks independent corroboration"),
        ("unverified claim", 2, 0.0, "No decisive claim"),
        ("screened out", 2, 0.0, "No decisive claim"),
        ("typed", 2, 0.0, "No decisive claim"),
        ("what-if", 2, 0.0, "No decisive claim"),
        ("metric only", 2, 0.0, "No decisive claim"),
        ("judge did not name claim", 2, 0.0, "No decisive claim"),
    ],
)
def test_adjustment_cap(case, materiality, cap, reason):
    date = dt.date(2026, 12, 9)
    official = case in {"official", "judge did not name claim"}
    a = Document(
        doc_id="A",
        date=date,
        kind=Kind.FILING if official else Kind.NEWS,
        company="S01",
        source="Publisher One",
        text="S01 announces an open offer for Alpha Motors.",
    )
    b = Document(
        doc_id="B",
        date=date,
        kind=Kind.NEWS,
        company="S01",
        source="The Publisher One" if case == "same publisher" else "Publisher Two",
        text="Sources say S01 announces an open offer for Alpha Motors.",
    )
    if case == "typed":
        a.meta["added_live"] = "typed"
    if case == "what-if":
        a.meta["what_if"] = True
    if case == "different event":
        b.text = "Sources say S01 announces an open offer for Beta Conveyors."
    docs = {"A": a}
    screened = {
        "A": Screening(
            doc_id="A", origin="A", status=DocStatus.UNVERIFIED if case == "screened out" else DocStatus.ACCEPTED
        )
    }
    if case in {"two publishers", "same publisher", "same origin", "different event"}:
        docs["B"] = b
        screened["B"] = Screening(doc_id="B", origin="A" if case == "same origin" else "B", status=DocStatus.ACCEPTED)
    claim = Claim(
        claim_id="S01:C1",
        company="S01",
        text=a.text,
        materiality=materiality,
        verified=case != "unverified claim",
        citations=[] if case == "metric only" else [Citation(doc_id="A", passage_id="A#p0", quote=a.text)],
        metric_ids=["S01:ret_20d"] if case == "metric only" else [],
    )
    judge = agents.JudgeOut(
        lean="lower",
        strength=2,
        decisive_claim_ids=["S01:C2" if case == "judge did not name claim" else claim.claim_id],
        thesis="",
        strongest_objection="",
        what_would_change="",
    )
    adj, actual_cap, actual_reason, decisive = agents.adjustment_gate(judge, [claim], docs, screened)
    assert actual_cap == cap
    assert adj == -cap
    assert reason in actual_reason
    assert decisive == ([claim.claim_id] if cap else [])


def test_display_requires_a_verified_reference_for_each_sentence():
    c = Claim(claim_id="M&M:C1", company="M&M", text="The board approved the accounts.", verified=True)
    bad = c.model_copy(update={"claim_id": "M&M:C2", "verified": False})
    m = Metric(metric_id="M&M:ret_20d", company="M&M", name="ret_20d", value=0.05, formula="return", window="20 days")
    kept = ["The board approved the accounts. [M&M:C1]", "The stock rose 5% [M&M:C1, M&M:ret_20d]."]
    dropped = ["The company suspended its dividend.", "The CEO left [M&M:C2].", "Profit rose 5% [M&M:C1]."]
    clean, removed = agents.faithful_text(
        " ".join([dropped[0], kept[0], dropped[1], kept[1], dropped[2]]), [c, bad], [m]
    )
    assert clean == " ".join(kept)
    assert removed == dropped


def test_pipeline_filters_display_but_preserves_model_inputs():
    unsupported = "The company suspended its dividend."
    supported = "Net profit was 1,240 crore [S01:C1]."
    mixed = f"{unsupported} {supported}"
    seen = {}

    def model(model_name, system, prompt, schema):
        seen.setdefault(schema.__name__, []).append(prompt)
        out = fake_llm(model_name, system, prompt, schema)
        if schema is agents.ResearchOut:
            filing = next(c for c in out["claims"] if c["citations"][0]["passage_id"].startswith("S01-R1#"))
            return {"claims": [{**filing, "materiality": 1}]}
        if schema is agents.ViewOut:
            out["argument"] = mixed
        if schema is agents.ChallengeOut:
            out["objection"] = mixed
        if schema is agents.JudgeOut:
            out.update(
                lean="raise",
                strength=2,
                decisive_claim_ids=["S01:C1"],
                thesis=mixed,
                strongest_objection=mixed,
                what_would_change=mixed,
            )
        if schema is agents.ExplainOut:
            out.update(headline=unsupported, plain=mixed, risk_note=unsupported)
        return out

    d = Desk(market(), LLM(fake=model))
    d.base.loc["S01", "p_base"] = 0.55
    d.backtest["brake"] = {"drawdown": -0.08, "exposure_scale": 0.5}
    d.run_all(["S01"], emit=lambda _: None)
    r = d.results["S01"]
    f = r.forecast
    assert not r.error and "error" not in r.explanation
    assert f.adjustment == f.adjustment_cap == 0.15
    assert d.weights["S01"] == pytest.approx(0.05)
    assert all(v.argument == v.challenge == supported for v in f.views)
    assert f.thesis == f.strongest_objection == f.what_would_change == r.explanation["plain"] == supported
    assert r.explanation["headline"] == f"{f.p_final:.0%} chance to beat the index"
    assert r.explanation["risk_note"] == agents.GUARDRAIL
    assert len(r.dropped_text) == 12
    assert all(mixed in prompt for prompt in seen["ChallengeOut"] + seen["JudgeOut"])
    assert f"Thesis: {mixed}" in seen["ExplainOut"][0]
    assert "62% chance" in seen["ExplainOut"][0]
    assert "Paper-portfolio weight: 10%" in seen["ExplainOut"][0]
    d.explain("S01")
    assert len(r.dropped_text) == 12


def paper_history(final_price):
    dates = pd.bdate_range("2026-11-02", periods=8, name="date")
    close = pd.DataFrame({"S01": [100, 200, 100, 100, 100, 100, 100, final_price]}, index=dates)
    keys = pd.MultiIndex.from_product([dates[:-1], close.columns], names=["date", "company"])
    oos = pd.DataFrame({"p_model": 0.70, "base_rate": 0.5}, index=keys)
    panel = pd.DataFrame({"vol_20d": 0.25}, index=keys)
    sector = pd.Series({"S01": "Banks"})
    return portfolio.backtest(close, oos, panel, sector, close["S01"], 1.0, holdout_start=str(dates[2].date()))


def test_backtest_performance_starts_when_shrink_is_frozen():
    bt = paper_history(100)
    assert (bt["period_start"], bt["period_end"]) == ("2026-11-04", "2026-11-11")
    for strategy in (
        "probability tilt (ours)",
        "capped equal weight",
        "capped inverse volatility",
        "index (benchmark)",
    ):
        assert bt[strategy]["days"] == 5
        assert bt[strategy]["total_return"] == bt[strategy]["max_drawdown"] == 0.0


def test_live_book_uses_the_closing_drawdown_brake():
    d = Desk(market(), LLM(fake=fake_llm))
    d.base.loc["S01", "p_base"] = 0.65
    d.backtest = paper_history(20)  # the name cap is 10%, so an 80% price drop is an 8% book drawdown
    d.run_all(["S01"], emit=lambda _: None)
    assert d.backtest["probability tilt (ours)"]["max_drawdown"] == -0.08
    assert d.portfolio["brake"] == {"drawdown": -0.08, "exposure_scale": 0.5}
    assert d.weights["S01"] == pytest.approx(0.05)
    assert d.portfolio["cash"] == pytest.approx(0.95)
