import datetime as dt

import pandas as pd
import pytest

from desk.live import verify_official
from desk.llm import LLM
from desk.pipeline import Desk
from desk.schemas import Document, Kind

from .synthetic import fake_llm, market

PRICE_DATE = dt.date(2026, 12, 9)
RECEIPT = "2026-12-10T19:00:00+00:00"
QUOTE = "The MPC decided to raise the policy repo rate by 75 bps to 7.75%."
URL = "https://www.rbi.org.in/example"


def release(day):
    return Document(
        doc_id=f"RBI-{day}",
        kind=Kind.MACRO,
        date=day,
        source="RBI",
        title="Monetary Policy Statement",
        text=QUOTE,
        meta={"url": URL},
    )


def submission():
    return Document(
        doc_id="LIVE-RATE",
        kind=Kind.MACRO,
        date=PRICE_DATE,
        source="judge",
        text="RBI raised the repo rate.",
        meta={"added_live": RECEIPT},
    )


@pytest.mark.parametrize("day", [10, 11, 12])
def test_cutoff_uses_india_receipt_date(day):
    doc = submission()
    official = release(dt.date(2026, 12, day))
    match = verify_official(doc, [official], PRICE_DATE)
    assert (match.doc if match else None) == (official if day <= 11 else None)
    today = doc.model_copy(update={"text": f"{doc.text.rstrip('.')} today."})
    match = verify_official(today, [official], PRICE_DATE)
    assert (match.doc if match else None) == (official if day <= 11 else None)
    if day == 12:
        explicitly_dated = doc.model_copy(update={"text": f"On {official.date}, {doc.text}"})
        assert verify_official(explicitly_dated, [official], PRICE_DATE) is None


def test_missing_receipt_falls_back_to_price_date():
    doc = submission().model_copy(update={"meta": {}})
    official = release(PRICE_DATE)
    later = release(PRICE_DATE + dt.timedelta(days=1))
    assert verify_official(doc, [official, later], PRICE_DATE).doc == official


@pytest.fixture
def desk(monkeypatch):
    m = market()
    shift = m.prices["date"].max().date() - PRICE_DATE
    m.prices["date"] -= pd.Timedelta(shift)
    m.docs = [doc.model_copy(update={"date": doc.date - shift}) for doc in m.docs]
    monkeypatch.setenv("DESK_LLM", "replay")
    d = Desk(m, LLM(fake=fake_llm), rounds=2)
    d.run_all(emit=lambda _: None)
    monkeypatch.setattr("desk.pipeline.LIVE_FULL", len(d.companies))
    return d


def test_verified_rbi_answer_survives_replay_miss(desk, monkeypatch):
    official = release(dt.date(2026, 12, 11))
    lookups = []

    def fetch(company):
        lookups.append(company)
        return [official] if company is None else []

    monkeypatch.setattr(desk, "live_check", fetch)
    desk.llm = LLM()
    desk.llm.cache.clear()
    before = {c: r.forecast for c, r in desk.results.items()}
    weights = desk.weights.copy()
    out = desk.add_item(submission())
    assert out["status"] == "accepted" and out["fresh_official"] == [official.doc_id]
    verification = out["verification"]
    assert verification["verified_by"] == official.doc_id
    assert verification["official_date"] == "2026-12-11"
    assert verification["official_title"] == official.title
    assert verification["quote"] == QUOTE and verification["official_url"] == URL
    scenario = out["scenario"]
    assert scenario["direction"] == "hike" and scenario["bp"] == 75 and scenario["events"] > 0
    assert out["pending_note"] == (
        "Verified. New forecast pending: the research agents could not run (Replay answer missing)."
    )
    assert out["changes"] == []
    assert all(r.error.startswith("Replay answer missing") for r in desk.results.values())
    assert {c: r.forecast for c, r in desk.results.items()} == before
    pd.testing.assert_series_equal(desk.weights, weights)
    assert desk.as_of.date() == PRICE_DATE and desk.llm.usage["calls"] == 0

    duplicate = desk.add_item(submission().model_copy(update={"doc_id": "LIVE-DUPLICATE"}))
    assert duplicate == {"doc_id": "LIVE-RATE", "duplicate": True, "changes": []}
    assert lookups == [None]
    assert sum(doc.doc_id == official.doc_id for doc in desk.m.docs) == 1
    assert desk.store.docs[official.doc_id].text == QUOTE

    filing = submission().model_copy(
        update={
            "doc_id": "LIVE-FABRICATED",
            "kind": Kind.FILING,
            "company": "S03",
            "text": "The company declared an interim dividend of 500 rupees per share.",
        }
    )
    prior = desk.results.copy()
    out = desk.add_item(filing)
    assert out["status"] == "unverified" and out["changes"] == out["fresh_official"] == []
    assert desk.results == prior and desk.llm.usage["calls"] == 0
    pd.testing.assert_series_equal(desk.weights, weights)


def test_changes_explain_missing_thesis(desk, monkeypatch):
    official = release(dt.date(2026, 12, 11))
    monkeypatch.setattr(desk, "live_check", lambda _: [official])

    def blank_thesis(model, system, prompt, schema):
        out = fake_llm(model, system, prompt, schema)
        if schema.__name__ == "JudgeOut":
            out["thesis"] = " "
        return out

    desk.llm.fake = blank_thesis
    out = desk.add_item(submission())
    assert out["changes"]
    assert all(c["why"] == "No thesis was produced for this forecast." for c in out["changes"])
