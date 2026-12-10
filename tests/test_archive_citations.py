import datetime as dt
import os
import re
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from desk import app as webapp
from desk.data import load
from desk.fetch import fetch, write_docs
from desk.guard import normalize
from desk.schemas import Citation, Claim, DocStatus, Document, Kind, Screening
from desk.sources import news, prices
from desk.store import Store
from desk.verify import check_claim

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def archive(tmp_path):
    (tmp_path / "companies.csv").write_text("company,name\nM&M,Mahindra & Mahindra Ltd.\nBAJAJ-AUTO,Bajaj Auto Ltd.\n")
    return tmp_path


def test_news_outage_preserves_archive(archive, monkeypatch):
    doc = Document(doc_id="old", kind=Kind.NEWS, date=dt.date(2026, 12, 8), text="Previously fetched news.")
    path = archive / "documents-news.jsonl.gz"
    write_docs(path, [doc])
    before = path.read_bytes()

    def offline(*args, **kwargs):
        raise OSError("feed unavailable")

    monkeypatch.setattr(news, "get", offline)
    monkeypatch.setattr(news.time, "sleep", lambda _: None)
    status = fetch(archive, only=["news"])["news"]

    assert status["ok"] is False and "news returned no documents" in status["error"]
    assert path.read_bytes() == before


def _prices(missing=None):
    fields = pd.MultiIndex.from_product([["Close", "Adj Close", "Volume"], ["M&M.NS", "BAJAJ-AUTO.NS", "^NSEI"]])
    data = pd.DataFrame(100.0, columns=fields, index=pd.DatetimeIndex(["2026-01-01"]))
    if missing:
        data.loc[:, (slice(None), missing)] = float("nan")
    return data


@pytest.mark.parametrize(("missing", "reason"), [("BAJAJ-AUTO.NS", "BAJAJ-AUTO"), ("^NSEI", "NIFTY 50")])
def test_incomplete_prices_preserve_both_archives(archive, monkeypatch, missing, reason):
    monkeypatch.setattr(prices.yf, "download", lambda *args, **kwargs: _prices(missing))
    old_prices, old_index = archive / "prices.csv.gz", archive / "index.csv.gz"
    old_prices.write_bytes(b"previous prices")
    old_index.write_bytes(b"previous index")

    status = fetch(archive, only=["prices"])["prices"]

    assert status["ok"] is False and f"missing closing prices for {reason}" in status["error"]
    assert old_prices.read_bytes() == b"previous prices"
    assert old_index.read_bytes() == b"previous index"


def test_price_replacement_failure_restores_previous_pair(archive, monkeypatch):
    monkeypatch.setattr(prices.yf, "download", lambda *args, **kwargs: _prices())
    old_prices, old_index = archive / "prices.csv.gz", archive / "index.csv.gz"
    old_prices.write_bytes(b"previous prices")
    old_index.write_bytes(b"previous index")
    replace = os.replace

    def fail_index(src, dst):
        if dst == old_index:
            raise OSError("index replacement failed")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_index)
    status = fetch(archive, only=["prices"])["prices"]

    assert status["ok"] is False and "index replacement failed" in status["error"]
    assert old_prices.read_bytes() == b"previous prices"
    assert old_index.read_bytes() == b"previous index"
    assert not list(archive.glob(".*"))


def test_verifier_returns_original_span_from_cited_passage():
    passage = "The ﬁrm’s Cafe\u0301 division\n\t opened — a new plant"
    doc = Document(
        doc_id="filing",
        kind=Kind.FILING,
        date=dt.date(2026, 12, 8),
        company="M&M",
        text=f"📄 {passage}.\n{'x' * 620}\n{passage}.",
        meta={"url": "https://example.org/filing"},
    )
    store = Store([doc])
    pid = store.by_doc[doc.doc_id][-1]
    screening = {doc.doc_id: Screening(doc_id=doc.doc_id, status=DocStatus.ACCEPTED)}
    citation = Citation(doc_id=doc.doc_id, passage_id=pid, quote='"The firm\'s CAFÉ division opened - a new plant."')
    claim = Claim(company="M&M", text="The firm opened a new plant.", citations=[citation])

    verified = check_claim(claim, store, screening)

    assert verified.verified
    match = verified.citations[0]
    assert match.start == doc.text.rindex(passage)
    assert doc.text[match.start : match.end] == passage
    assert match.url == doc.meta["url"]
    citation.quote = "The firm commissioned a new plant."
    assert not check_claim(claim, store, screening).verified


def test_viewer_claim_references_accept_ticker_punctuation():
    src = (ROOT / "desk/static/app.js").read_text(encoding="utf-8")
    pattern = re.search(r"function withCites\(text\).*?\.split\(/(.*?)/\)", src, re.S)[1]
    claim_lookup = src.split("function claimFor", 1)[1].split("function metricFor", 1)[0]
    assert re.findall(pattern, "[M&M:C1] [BAJAJ-AUTO:C2]") == ["[M&M:C1]", "[BAJAJ-AUTO:C2]"]
    assert "x.company === CURRENT.forecast.company && x.claim_id === id" in claim_lookup
    assert "ids.every((id) => claimFor(id) || metricFor(id) || pendingMetric(id))" in src


def test_all_saved_verified_citations_have_served_spans(monkeypatch):
    _, results = webapp._read_saved(ROOT / "outputs", None)
    store = Store(load(ROOT / "data").docs)
    desk = SimpleNamespace(results=results, store=store, metrics={}, screening={})
    monkeypatch.setattr(webapp, "DESK", desk)
    client = TestClient(webapp.app)
    expected = sum(len(c.citations) for r in results.values() for c in r.claims if c.verified)
    checked = 0
    for company in results:
        response = client.get(f"/api/company/{quote(company, safe='')}")
        assert response.status_code == 200
        for claim in response.json()["claims"]:
            if not claim["verified"]:
                continue
            for citation in claim["citations"]:
                pid = citation["passage_id"]
                response = client.get(f"/api/passage/{quote(pid, safe='')}", params={"quote": citation["quote"]})
                assert response.status_code == 200
                result = response.json()
                start, end = result["start"], result["end"]
                assert start is not None and end is not None, (claim["claim_id"], pid)
                assert result["passage"]["start"] <= start < end <= result["passage"]["end"]
                assert normalize(result["doc"]["text"][start:end]) == normalize(citation["quote"]).strip(" .\"'")
                assert result["doc"]["url"].startswith("https://")
                checked += 1
    assert checked == expected > 0
