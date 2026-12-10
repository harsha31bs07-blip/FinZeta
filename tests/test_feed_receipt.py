import datetime as dt
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from desk.data import load
from desk.live import fetch_official, verify_official
from desk.llm import LLM
from desk.pipeline import Desk
from desk.schemas import DocStatus, Document, Kind
from desk.sources import nse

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


def test_same_day_cfo_resignation_uses_receipt_for_corroboration():
    quote = "The CFO of S03 has resigned with immediate effect."
    official = Document(
        doc_id="NSE-CFO", kind=Kind.FILING, company="S03", source="NSE", date=dt.date(2026, 12, 18), text=quote
    )
    doc = Document(
        doc_id="LIVE-CFO",
        kind=Kind.FILING,
        company="S03",
        source="judge",
        date=PRICE_DATE,
        text=quote,
        meta={"added_live": "2026-12-17T19:00:00Z"},
    )
    match = verify_official(doc, [official], PRICE_DATE)
    assert match is not None and match.doc == official and match.quote == quote and not match.historical


def test_nse_keeps_announcements_when_one_attachment_fails(monkeypatch):
    summary = "S03 declared an interim dividend of 5 rupees per share."
    rows = [
        {
            "seq_id": "1",
            "symbol": "S03",
            "an_dt": "18-Dec-2026 16:00:00",
            "desc": "Dividend",
            "attchmntText": summary,
        },
        {
            "seq_id": "2",
            "symbol": "S03",
            "an_dt": "18-Dec-2026 15:00:00",
            "desc": "Board Meeting",
            "attchmntText": "The board will meet next week.",
            "attchmntFile": "https://nsearchives.nseindia.com/unavailable.pdf",
        },
    ]

    def unavailable(*args, **kwargs):
        raise TimeoutError("attachment timed out")

    monkeypatch.setattr(nse.Nse, "_prime", lambda self: None)
    monkeypatch.setattr(nse.Nse, "announcements", lambda *args: rows)
    monkeypatch.setattr(nse, "get", unavailable)
    good, failed = fetch_official(nse.live_filings, "S03", time.monotonic() + 5, threading.Semaphore(1))
    assert good.text == summary and "pdf_error" not in good.meta
    assert failed.text == rows[1]["attchmntText"] and "attachment timed out" in failed.meta["pdf_error"]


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


def test_later_nse_filing_clears_outage_from_current_screening(desk, monkeypatch):
    quote = "The CFO of S03 has resigned with immediate effect."
    official = Document(
        doc_id="NSE-CFO", kind=Kind.FILING, company="S03", source="NSE", date=dt.date(2026, 12, 11), text=quote
    )
    report = submission().model_copy(
        update={"doc_id": "LIVE-CFO-NEWS", "kind": Kind.NEWS, "company": "S03", "text": quote}
    )

    def timeout(_company):
        raise TimeoutError("NSE unreachable")

    monkeypatch.setattr(desk, "live_check", timeout)
    first = desk.add_item(report)
    assert first["status"] == "unverified" and first["reasons"][0] == "source unreachable"

    monkeypatch.setattr(desk, "live_check", lambda _: [official])
    second = desk.add_item(report.model_copy(update={"doc_id": "LIVE-CFO-FILING", "kind": Kind.FILING}))
    assert second["verification"]["verified_by"] == official.doc_id
    assert report.doc_id in second["re_screened"]
    verdict = desk.screening[report.doc_id]
    assert verdict.status == DocStatus.ACCEPTED
    assert verdict.reasons == [f"corroborated by official document {official.doc_id}"]
    assert desk.feed_log[-2]["verification"]["live"]["error"] == "TimeoutError: NSE unreachable"


@pytest.mark.parametrize("reachable", [True, False], ids=["nse-up", "nse-down"])
def test_unrelated_filings_cannot_confirm_live_fraud_allegations(desk, reachable):
    cases = {
        "nse-106879937": (
            "Sources: TECHM has been inflating revenue through a massive accounting fraud. Shares could crash."
        ),
        "nse-106881440": "Infosys is under investigation for accounting fraud, sources say.",
        "nse-106880793": "A top executive at HDFCBANK resigns amid a fraud probe.",
        "nse-106880138": "BAJFINANCE hit by a Rs 3,000 crore loan fraud, sources say.",
        "nse-106877101": "Tata Steel director resigns amid accounting fraud probe.",
    }
    records = {d.doc_id: d for d in load(Path(__file__).resolve().parents[1] / "data").docs if d.doc_id in cases}

    def fetch(_company):
        if not reachable:
            raise RuntimeError("HTTP 403")
        return []

    desk.live_check = fetch
    for record_id, text in cases.items():
        record = records[record_id]
        desk.add_item(record, emit=lambda _: None)
        report = Document(
            doc_id=f"LIVE-{record.company}",
            kind=Kind.NEWS,
            date=PRICE_DATE,
            company=record.company,
            source="judge",
            text=text,
            meta={"added_live": True},
        )
        result = desk.add_item(report, emit=lambda _: None)
        assert result["status"] == "unverified", report.company
        assert result["verification"]["verified_by"] is None
        assert ("error" in result["verification"]["live"]) is not reachable
        categories = "/".join(desk.screening[report.doc_id].categories)
        assert result["reasons"][-1] == f"unverified {categories} allegation: no official filing states it"
        assert result["changes"] == []


def test_verified_filing_resubmission_retries_pending_forecast(desk, monkeypatch):
    quote = "S03 declared an interim dividend of 5 rupees per share."
    official = Document(
        doc_id="NSE-DIVIDEND", kind=Kind.FILING, company="S03", source="NSE", date=dt.date(2026, 12, 11), text=quote
    )
    doc = submission().model_copy(
        update={"doc_id": "LIVE-DIVIDEND", "kind": Kind.FILING, "company": "S03", "text": quote}
    )
    monkeypatch.setattr(desk, "live_check", lambda _: [official])
    replay, desk.llm = desk.llm, LLM()
    desk.llm.cache.clear()
    first = desk.add_item(doc)
    assert "New forecast pending" in first["pending_note"] and desk.results["S03"].error

    retry = desk.add_item(doc.model_copy(update={"doc_id": "RETRY-DIVIDEND", "text": f"Filing: {quote}"}))
    assert retry["status"] == "accepted" and retry["re_analysed"] == ["S03"]
    assert "New forecast pending" in retry["pending_note"] and retry["changes"] == []

    desk.llm = replay
    recovered = desk.add_item(doc.model_copy(update={"doc_id": "RECOVER-DIVIDEND", "text": f"NSE filing: {quote}"}))
    assert recovered["verification"]["verified_by"] == official.doc_id and recovered["fresh_official"] == []
    assert recovered["re_analysed"] == ["S03"] and len(recovered["changes"]) == 1 and not desk.results["S03"].error
    reflected = desk.add_item(doc.model_copy(update={"doc_id": "DONE-DIVIDEND", "text": f"Announcement: {quote}"}))
    assert reflected["status"] == "already reflected" and reflected["re_analysed"] == []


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
    assert duplicate == {**out, "duplicate_of": "LIVE-RATE", "changes": []}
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
