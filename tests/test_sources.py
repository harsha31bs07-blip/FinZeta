"""Offline checks of the data adapters: company matching, NSE mapping, price repairs, multi-file loading."""

import datetime as dt
import gzip

import pandas as pd
import pytest

from desk.data import load
from desk.schemas import Document, Kind
from desk.sources import news, nse
from desk.sources.prices import repair_breaks

COMPANIES = pd.DataFrame(
    [
        ("HDFCBANK", "HDFC Bank Ltd."),
        ("HDFCLIFE", "HDFC Life Insurance Company Ltd."),
        ("RELIANCE", "Reliance Industries Ltd."),
        ("SBIN", "State Bank of India"),
        ("SBILIFE", "SBI Life Insurance Company Ltd."),
        ("M&M", "Mahindra & Mahindra Ltd."),
        ("TECHM", "Tech Mahindra Ltd."),
        ("BSE", "BSE Ltd."),
        ("TCS", "Tata Consultancy Services Ltd."),
        ("ITC", "ITC Ltd."),
    ],
    columns=["company", "name"],
)
MS = news.matchers(COMPANIES)


def test_news_matching_keeps_siblings_apart():
    assert news.match("HDFC Bank net profit rises 11%", MS) == ["HDFCBANK"]
    assert news.match("HDFC Life Insurance raises premium targets", MS) == ["HDFCLIFE"]
    assert news.match("Reliance Power shares jump", MS) == []
    assert news.match("Reliance Industries and RIL AGM", MS) == ["RELIANCE"]
    assert news.match("SBI Life Insurance Q2 results", MS) == ["SBILIFE"]
    assert news.match("SBI cuts lending rate", MS) == ["SBIN"]
    assert news.match("Tech Mahindra bags deal", MS) == ["TECHM"]
    assert news.match("Mahindra & Mahindra tractor sales", MS) == ["M&M"]
    assert news.match("Sensex ends higher; listed on the BSE", MS) == []
    assert news.match("BSE Ltd shares surge", MS) == ["BSE"]
    assert news.match("Itchy ITC itself", MS) == ["ITC"] and news.match("the itc is lower", MS) == []


def test_news_noise_and_canonical_url():
    assert news.NOISE.search("10 stocks to watch today") and news.NOISE.search(
        "Adani Enterprises (ADEL.NS) | Stock Price & Latest News"
    )
    assert not news.NOISE.search("Maruti Suzuki November sales rise 3%")
    assert news.canonical("https://WWW.Mint.com/a/b/?utm_source=x") == news.canonical("https://www.mint.com/a/b")


NSE_ITEM = {
    "an_dt": "01-Dec-2026 16:23:50",
    "attchmntFile": "https://nsearchives.nseindia.in/corporate/x.pdf",
    "attchmntText": "Reliance Industries Limited has informed the Exchange about Action(s) taken or orders passed",
    "desc": "Action(s) taken or orders passed",
    "hasXbrl": True,
    "seq_id": "106875584",
    "sm_isin": "INE002A01018",
    "sm_name": "Reliance Industries Limited",
    "symbol": "RELIANCE",
}


def test_nse_item_becomes_a_tier1_document():
    d = nse.to_doc(NSE_ITEM, "2026-12-09T19:00:00+05:30")
    assert (d.doc_id, d.kind, d.date, d.company, d.source) == (
        "nse-106875584",
        Kind.FILING,
        dt.date(2026, 12, 1),
        "RELIANCE",
        "NSE",
    )
    assert d.tier == 1 and d.meta["url"].endswith("x.pdf") and d.meta["published_at"].endswith("+05:30")
    res = nse.to_doc(
        {
            **NSE_ITEM,
            "desc": "Outcome of Board Meeting",
            "seq_id": "2",
            "attchmntText": "The company has submitted to the Exchange, the financial results "
            "for the period ended September 30, 2026.",
        },
        "t",
    )
    assert res.kind == Kind.RESULT
    assert nse.to_doc({**NSE_ITEM, "desc": "Trading Window", "seq_id": "3"}, "t") is None
    assert (
        nse.to_doc(
            {
                **NSE_ITEM,
                "desc": "Analysts/Institutional Investor Meet/Con. Call Updates",
                "attchmntText": "Schedule of meet",
            },
            "t",
        )
        is None
    )
    tr = nse.to_doc(
        {
            **NSE_ITEM,
            "desc": "Analysts/Institutional Investor Meet/Con. Call Updates",
            "seq_id": "4",
            "attchmntText": "Transcript of the earnings call",
        },
        "t",
    )
    assert tr.kind == Kind.TRANSCRIPT


def test_pdf_letterhead_is_stripped_and_text_capped():
    raw = (
        "Regd. Office: Nariman Point\nCIN L17110MH1973\n\nSub: Outcome of Board Meeting\nThe Board approved results.\n"
        + "x " * 30000
    )
    out = nse.clean_pdf(raw, 500)
    assert out.startswith("Sub: Outcome of Board Meeting") and len(out) <= 500 and "Nariman" not in out


def _frame(company, closes, start="2026-01-01"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"date": dates, "company": company, "close": closes, "adj_close": closes, "volume": 100.0})


def test_price_repairs_fix_splits_and_demergers_but_keep_real_shocks():
    split = _frame("SPLITCO", [300, 303, 301, 200, 202, 201])  # confirmed 3:2 split Yahoo left unadjusted
    crash = _frame("CRASHCO", [150, 151, 150, 100, 101, 99])  # a real -33% fall that looks like 3:2
    shock = _frame("SHOCKCO", [100, 99, 72, 71, 70, 72])  # -27%: a real move
    demerger = _frame("TMPV", [1000, 990, 400, 405, 410, 408], start="2025-10-09")
    out, notes = repair_breaks(pd.concat([split, crash, shock, demerger]), confirmed={"SPLITCO": ("2026-01-06", 1.5)})
    s = out[out.company == "SPLITCO"]["close"].tolist()
    assert abs(s[0] - 200) < 1e-9 and s[3] == 200  # earlier prices rescaled by 1.5
    assert out[out.company == "CRASHCO"]["close"].tolist() == [150, 151, 150, 100, 101, 99]
    assert out[out.company == "SHOCKCO"]["close"].tolist() == [100, 99, 72, 71, 70, 72]
    assert out[out.company == "TMPV"]["date"].min() == pd.Timestamp("2025-10-14")
    assert {n["rule"] for n in notes} == {
        "split 1.5:1 left unadjusted by Yahoo",
        "demerger",
        "kept: no confirmed corporate action",
    }
    assert {n["company"] for n in notes if n["rule"].startswith("kept")} == {"CRASHCO", "SHOCKCO"}


def test_load_reads_every_documents_file_once(tmp_path):
    pd.DataFrame({"company": ["A"], "sector": ["X"]}).to_csv(tmp_path / "companies.csv", index=False)
    pd.DataFrame({"date": ["2026-01-01", "2026-01-02"], "company": ["A", "A"], "close": [1.0, 1.1]}).to_csv(
        tmp_path / "prices.csv.gz", index=False
    )

    def mk(i, c):
        return Document(doc_id=i, kind=Kind.NEWS, date=dt.date(2026, 1, 2), company=c, text="t").model_dump_json()

    for name, ids in (("nse", ["a", "b"]), ("news", ["b", "c"])):
        with gzip.open(tmp_path / f"documents-{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("\n".join(mk(i, "A") for i in ids) + "\n")
    assert sorted(d.doc_id for d in load(tmp_path).docs) == ["a", "b", "c"]


def test_live_rbi_check_rejects_an_html_error_page_but_accepts_a_feed_with_nothing_relevant(monkeypatch):
    from types import SimpleNamespace

    from desk import fetch
    from desk.sources import rbi

    page = b"<html><body><h1>Service unavailable</h1></body></html>"
    monkeypatch.setattr(rbi, "get", lambda url, **kw: SimpleNamespace(content=page))
    with pytest.raises(RuntimeError):
        fetch.live_check(None)
    feed = (
        b'<?xml version="1.0"?><rss version="2.0"><channel><title>RBI</title>'
        b"<item><title>RBI releases weekly statistical supplement</title>"
        b"<link>https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=1</link>"
        b"<pubDate>Mon, 07 Dec 2026 10:00:00 +0530</pubDate></item></channel></rss>"
    )
    monkeypatch.setattr(rbi, "get", lambda url, **kw: SimpleNamespace(content=feed))
    assert fetch.live_check(None) == []
