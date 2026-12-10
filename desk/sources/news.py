"""Market and company news (tier 2): headlines and the publisher's RSS summary, with a link to the article.

Sources: RSS feeds of The Economic Times, Mint, Business Standard and The Hindu BusinessLine, plus Google News search
RSS per company (whitelisted publishers only). Full articles are never copied; copyright stays with the publishers."""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import re
import time
from urllib.parse import quote, urlsplit

import feedparser
import pandas as pd
from bs4 import BeautifulSoup

from ..schemas import Document, Kind
from . import IST, get, now_iso

FEEDS = {
    "Economic Times": [
        "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146842.cms",
    ],
    "Mint": ["https://www.livemint.com/rss/markets", "https://www.livemint.com/rss/companies"],
    "Business Standard": [
        "https://www.business-standard.com/rss/markets-106.rss",
        "https://www.business-standard.com/rss/companies-101.rss",
    ],
    "BusinessLine": [
        "https://www.thehindubusinessline.com/markets/feeder/default.rss",
        "https://www.thehindubusinessline.com/companies/feeder/default.rss",
    ],
}
GNEWS = "https://news.google.com/rss/search?q={q}+when:{d}d&hl=en-IN&gl=IN&ceid=IN:en"
PUBLISHERS = {
    "The Economic Times": "Economic Times",
    "Economic Times": "Economic Times",
    "ET Now": "Economic Times",
    "Mint": "Mint",
    "Livemint": "Mint",
    "Business Standard": "Business Standard",
    "The Hindu BusinessLine": "BusinessLine",
    "BusinessLine": "BusinessLine",
    "Moneycontrol": "Moneycontrol",
    "Reuters": "Reuters",
    "Bloomberg": "Bloomberg",
    "The Hindu": "The Hindu",
    "Financial Express": "Financial Express",
    "The Financial Express": "Financial Express",
    "Business Today": "Business Today",
    "CNBC TV18": "CNBC-TV18",
    "CNBCTV18": "CNBC-TV18",
    "NDTV Profit": "NDTV Profit",
    "The Indian Express": "The Indian Express",
    "Hindustan Times": "Hindustan Times",
    "The Times of India": "Times of India",
    "Press Trust of India": "PTI",
}
# Not evidence about a company: stock-list roundups, live blogs and quote pages.
NOISE = re.compile(
    r"\b(\d+|ten|top)\s+(stocks|shares|picks)\b|stocks? to (watch|buy|bet)|among \d+|stocks in news|buzzing stocks|"
    r"stock price|share price|latest news|live updates|top gainers and losers",
    re.I,
)
MARKET = re.compile(
    r"\b(RBI|repo rate|inflation|CPI|GDP|rupee|crude|Brent|FPIs?|FIIs?|Fed|tariffs?|Sensex|Nifty|Union Budget)\b"
)

# symbol: (extra aliases, case-sensitive acronyms, sibling names that must not match)
ALIASES: dict[str, tuple[list[str], list[str], list[str]]] = {
    "RELIANCE": (
        ["Reliance Industries"],
        ["RIL"],
        [
            "Reliance Power",
            "Reliance Infra",
            "Reliance Capital",
            "Reliance Nippon",
            "Reliance General",
            "Reliance Communications",
            "Reliance Home",
            "Jio Financial",
        ],
    ),
    "TCS": (["Tata Consultancy"], ["TCS"], []),
    "HDFCBANK": (
        [],
        [],
        ["HDFC Life", "HDFC AMC", "HDFC Ergo", "HDFC Credila", "HDFC Securities", "HDFC Sky", "HDFC Mutual"],
    ),
    "HDFCLIFE": (["HDFC Life"], [], []),
    "ICICIBANK": ([], [], ["ICICI Prudential", "ICICI Lombard", "ICICI Securities"]),
    "INFY": (["Infosys"], [], []),
    "SBIN": (
        ["State Bank of India"],
        ["SBI"],
        ["SBI Life", "SBI Cards", "SBI Mutual", "SBI MF", "SBI General", "SBI Funds", "SBI Card"],
    ),
    "SBILIFE": (["SBI Life"], [], []),
    "BHARTIARTL": (["Bharti Airtel", "Airtel"], [], ["Airtel Africa", "Airtel Payments"]),
    "ITC": ([], ["ITC"], ["ITC Hotels", "ITC Infotech"]),
    "LT": (
        ["Larsen & Toubro", "Larsen and Toubro"],
        ["L&T"],
        ["L&T Finance", "L&T Technology", "LTIMindtree", "L&T Metro"],
    ),
    "KOTAKBANK": (["Kotak Mahindra Bank", "Kotak Bank"], [], []),
    "AXISBANK": ([], [], []),
    "HINDUNILVR": (["Hindustan Unilever"], ["HUL"], []),
    "BAJFINANCE": ([], [], ["Bajaj Finserv", "Bajaj Auto", "Bajaj Housing"]),
    "BAJAJFINSV": ([], [], []),
    "BAJAJ-AUTO": (["Bajaj Auto"], [], []),
    "MARUTI": (["Maruti Suzuki"], [], []),
    "M&M": (
        ["Mahindra & Mahindra", "Mahindra and Mahindra"],
        ["M&M"],
        [
            "Tech Mahindra",
            "Kotak Mahindra",
            "Mahindra Finance",
            "Mahindra Lifespace",
            "Mahindra Logistics",
            "Mahindra Holidays",
        ],
    ),
    "SUNPHARMA": (["Sun Pharma"], [], []),
    "TITAN": (["Titan Company"], [], ["Titan Intech"]),
    "ULTRACEMCO": (["UltraTech"], [], []),
    "NTPC": ([], ["NTPC"], ["NTPC Green"]),
    "ONGC": (["Oil and Natural Gas", "Oil & Natural Gas"], ["ONGC"], ["ONGC Videsh"]),
    "POWERGRID": (["Power Grid"], [], []),
    "TATASTEEL": ([], [], []),
    "TATACONSUM": (["Tata Consumer"], [], []),
    "TMPV": (["Tata Motors Passenger Vehicles", "Tata Motors PV", "Jaguar Land Rover"], ["TMPV", "JLR"], []),
    "ADANIENT": ([], [], []),
    "ADANIPORTS": (["Adani Ports"], ["APSEZ"], []),
    "ASIANPAINT": ([], [], []),
    "NESTLEIND": (["Nestle India"], [], []),
    "BEL": (["Bharat Electronics"], ["BEL"], []),
    "BSE": (["BSE Ltd"], [], []),
    "COALINDIA": ([], [], []),
    "DRREDDY": (["Dr Reddy's", "Dr. Reddy's"], [], []),
    "EICHERMOT": (["Eicher Motors", "Royal Enfield"], [], []),
    "ETERNAL": (["Eternal Ltd", "Zomato", "Blinkit"], [], []),
    "GRASIM": ([], [], []),
    "HCLTECH": (["HCLTech", "HCL Technologies"], [], []),
    "HINDALCO": ([], [], []),
    "INDIGO": (["InterGlobe Aviation", "IndiGo"], [], []),
    "JSWSTEEL": ([], [], ["JSW Energy", "JSW Infrastructure"]),
    "JIOFIN": (["Jio Financial"], [], []),
    "MAXHEALTH": (["Max Healthcare"], [], []),
    "SHRIRAMFIN": (["Shriram Finance"], [], []),
    "TECHM": (["Tech Mahindra"], [], []),
    "TRENT": (["Trent Ltd", "Zudio", "Westside"], [], []),
    "CIPLA": ([], [], []),
    "APOLLOHOSP": (["Apollo Hospitals"], [], []),
}


# Names that are ordinary words or bare acronyms: only their explicit aliases above may match ("BSE" alone is the
# exchange, "Trent" a footballer, "Titan" a submarine), so the official name is not added automatically.
NO_BARE_NAME = {"BSE", "ITC", "NTPC", "TRENT", "TITAN", "ETERNAL"}


def _alias(rx: str, case: bool = False) -> str:
    """Wrap a regex in case-insensitive mode unless case-sensitive matching is requested."""
    return rx if case else f"(?i:{rx})"


def matchers(companies: pd.DataFrame) -> dict[str, tuple[re.Pattern, re.Pattern | None]]:
    """Build a name pattern and an optional exclusion pattern for each company."""
    out = {}
    for _, r in companies.iterrows():
        sym = r["company"]
        extra, acr, neg = ALIASES.get(sym, ([], [], []))
        full = re.sub(r"\s+(Ltd\.?|Limited)$", "", r["name"]).strip()
        names = {*extra} if sym in NO_BARE_NAME else {full, *extra}
        pos = "|".join(
            [_alias(rf"\b{re.escape(n)}\b") for n in sorted(names, key=len, reverse=True)]
            + [rf"\b{re.escape(a)}\b" for a in acr]
        )
        negative = "|".join(_alias(rf"\b{re.escape(n)}\b") for n in sorted(neg, key=len, reverse=True))
        out[sym] = (re.compile(pos), re.compile(negative) if negative else None)
    return out


def match(text: str, ms: dict) -> list[str]:
    """Return the companies whose names appear in a text."""
    hits = []
    for sym, (pos, neg) in ms.items():
        t = neg.sub(lambda m: " " * len(m.group()), text) if neg else text
        if pos.search(t):
            hits.append(sym)
    return hits


def canonical(url: str) -> str:
    """URL host and path without query or trailing slash, for de-duplication."""
    u = urlsplit(url)
    return f"{u.netloc.lower()}{u.path.rstrip('/')}"


def norm_title(t: str) -> str:
    """Lower-case title with only letters, digits and spaces, for de-duplication."""
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def _when(e) -> dt.datetime | None:
    """Return the feed publication or update time in IST, if available."""
    for k in ("published_parsed", "updated_parsed"):
        if e.get(k):
            return dt.datetime(*e[k][:6], tzinfo=dt.timezone.utc).astimezone(IST)
    return None


def _clean(summary: str, publisher: str) -> str:
    """Extract plain summary text, remove a trailing publisher, and cap its length."""
    txt = html.unescape(BeautifulSoup(summary or "", "lxml").get_text(" "))
    txt = " ".join(txt.replace("\xa0", " ").split())
    return re.sub(rf"\s*{re.escape(publisher)}$", "", txt)[:600]


def _entries(url: str, now: dt.datetime) -> list:
    """Fetch one feed; refuse it if its newest item is older than 48 h (frozen feeds, e.g. Moneycontrol's)."""
    entries = feedparser.parse(get(url, timeout=25).content).entries
    stamps = [w for w in (_when(e) for e in entries) if w]
    if not stamps or now - max(stamps) > dt.timedelta(hours=48):
        raise RuntimeError(f"stale or empty feed: {url}")
    return entries


def build(companies: pd.DataFrame, days: int = 400) -> tuple[list[Document], dict]:
    """Collect news items that name the companies; return the documents and a status per feed."""
    fetched_at, now = now_iso(), dt.datetime.now(IST)
    ms = matchers(companies)
    items: list[
        dict
    ] = []  # direct feeds first, so a Google News copy of the same story merges into the publisher's own
    status: dict[str, str] = {}
    for publisher, urls in FEEDS.items():
        for url in urls:
            try:
                for e in _entries(url, now):
                    w = _when(e)
                    if w and e.get("title") and e.get("link"):
                        items.append(
                            {
                                "publisher": publisher,
                                "title": e.title.strip(),
                                "url": e.link,
                                "when": w,
                                "summary": _clean(e.get("summary", ""), publisher),
                                "feed": url,
                                "via": "rss",
                            }
                        )
                status[url] = "ok"
            except Exception as ex:
                status[url] = f"{type(ex).__name__}: {ex}"[:100]
    for _, r in companies.iterrows():
        q = quote('"' + re.sub(r"\s+(Ltd\.?|Limited)$", "", r["name"]) + '"')
        try:
            for e in feedparser.parse(get(GNEWS.format(q=q, d=min(days, 14)), timeout=25).content).entries:
                pub = PUBLISHERS.get((e.get("source") or {}).get("title", ""))
                w = _when(e)
                if pub and w and e.get("title"):
                    title = re.sub(rf"\s+-\s+{re.escape(e['source']['title'])}$", "", e.title.strip())
                    items.append(
                        {
                            "publisher": pub,
                            "title": title,
                            "url": e.link,
                            "when": w,
                            "summary": "",
                            "feed": "Google News search: " + r["company"],
                            "via": "google-news",
                        }
                    )
            status["gnews:" + r["company"]] = "ok"
        except Exception as ex:
            status["gnews:" + r["company"]] = f"{type(ex).__name__}: {ex}"[:100]
        time.sleep(1.0)
    docs, urls, titles = [], set(), set()
    for it in items:
        cu, nt = canonical(it["url"]), norm_title(it["title"])
        if cu in urls or nt in titles or (now - it["when"]).days > days or NOISE.search(it["title"]):
            continue
        urls.add(cu), titles.add(nt)
        text = it["title"] + (("\n\n" + it["summary"]) if it["summary"] else "")
        hits = match(it["title"] + " " + it["summary"], ms)
        if len(hits) > 2:  # a list article ("10 stocks to watch"): market-wide, not evidence about one company
            company, hits = None, []
        elif hits:
            company = next((h for h in hits if match(it["title"], {h: ms[h]})), hits[0])
        elif MARKET.search(text):
            company = None
        else:
            continue
        docs.append(
            Document(
                doc_id="news-" + hashlib.sha1(cu.encode()).hexdigest()[:12],
                kind=Kind.NEWS,
                date=it["when"].date(),
                company=company,
                source=it["publisher"],
                author=None,
                title=it["title"],
                text=text,
                meta={
                    "url": it["url"],
                    "published_at": it["when"].isoformat(),
                    "fetched_at": fetched_at,
                    "feed": it["feed"],
                    "channel": it["via"],
                    "matched_symbols": hits,
                    "title_hit": bool(company and match(it["title"], {company: ms[company]})),
                },
            )
        )
    per: dict[str | None, int] = {}
    kept = []
    for d in sorted(docs, key=lambda d: d.meta["published_at"], reverse=True):  # newest first, bounded per company
        per[d.company] = per.get(d.company, 0) + 1
        if per[d.company] <= (40 if d.company is None else 25):
            kept.append(d)
    meta = {
        "source": "RSS: Economic Times, Mint, Business Standard, BusinessLine; "
        "Google News search RSS (whitelisted publishers)",
        "fetched_at": fetched_at,
        "items_seen": len(items),
        "kept": len(kept),
        "companies_with_news": len({d.company for d in kept if d.company}),
        "feed_status": status,
    }
    return kept, meta
