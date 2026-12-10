"""Reserve Bank of India documents (tier 1, market-wide): monetary policy decisions and relevant press releases.

Source: rbi.org.in press-release pages and RSS. Cited with the page URL; content stored as published."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import feedparser
import pandas as pd
from bs4 import BeautifulSoup

from ..schemas import Document, Kind
from . import HIKES_2022_23, IST, get, now_iso

PAGE = "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid={}"
RSS = "https://www.rbi.org.in/pressreleases_rss.xml"
# Policy repo rate decisions of the last four meetings' worth of context: (decision date, change in bps, repo rate
# after, RBI press release id). Each page was fetched and read on 2026-12-09.
MPC = [
    ("2025-10-01", 0, 5.50, 61332),
    ("2025-12-05", -25, 5.25, 61749),
    ("2026-02-06", 0, 5.25, 62169),
    ("2026-04-08", 0, 5.25, 62514),
    ("2026-06-05", 0, 5.25, 62863),
    ("2026-08-05", 0, 5.25, 63287),
    ("2026-10-07", 25, 5.50, 63742),
    ("2026-12-04", 50, 6.00, 64116),
]
KEEP = re.compile(
    r"monetary policy|repo rate|policy rate|\bMPC\b|inflation|liquidity|\bCRR\b|\bSLR\b|risk weights?|"
    r"forex reserves|exchange rate|rupee",
    re.I,
)
DROP = re.compile(
    r"Directions under Section|Auction|Treasury Bills|Sovereign Gold|Money Supply|Penalty|"
    r"Cancellation of|Certificate of Registration",
    re.I,
)

_NUMBER = r"\d+(?:\.\d+)?"
BPS = r"(?:bps?|basis points?)\b"
PERCENT = r"(?:%|per\s+cent\b|percent\b)"
_DECISION = re.compile(
    r"\b(?:MPC|Monetary Policy Committee(?:\s*\(MPC\))?|RBI|Reserve Bank of India)\s+"
    r"(?:has\s+)?(?:voted(?:\s+unanimously)?|decided)\s+to\s+"
    r"(?P<action>increase|raise|hike|reduce|lower|cut|decrease|keep|retain|maintain)\s+"
    r"(?:the\s+)?(?:policy\s+)?repo\s+rate"
    r"(?:\s+under\s+the\s+liquidity\s+adjustment\s+facility(?:\s*\(LAF\))?)?"
    rf"(?:\s+by\s+(?P<bps>{_NUMBER})\s*{BPS})?"
    rf"\s+(?:unchanged\s+)?(?:to|at)\s+(?P<rate>{_NUMBER})\s*{PERCENT}",
    re.I,
)
_CLAUSE_END = re.compile(r"[.!?;](?=\s|$)|\n")
_PROPOSAL = re.compile(r"\b(?:dissent\w*|propos\w*|wanted|previous|prior|would|should|unless)\b", re.I)


@dataclass(frozen=True)
class RepoDecision:
    """One RBI policy decision on the repo rate."""

    date: dt.date
    direction: str
    bps: float | None
    rate: float
    quote: str


def repo_decision(doc: Document) -> RepoDecision | None:
    """Read the committee's operative decision and keep the exact source quote."""
    for match in _DECISION.finditer(doc.text):
        start = max((m.end() for m in _CLAUSE_END.finditer(doc.text, 0, match.start())), default=0)
        if _PROPOSAL.search(doc.text[start : match.start()]):
            continue
        action = match["action"].lower()
        direction = (
            "hike"
            if action in {"increase", "raise", "hike"}
            else "hold"
            if action in {"keep", "retain", "maintain"}
            else "cut"
        )
        bps = float(match["bps"]) if match["bps"] else 0.0 if direction == "hold" else None
        end = _CLAUSE_END.search(doc.text, match.end())
        stop = end.end() if end and end.group() in ".!?" else end.start() if end else len(doc.text)
        return RepoDecision(doc.date, direction, bps, float(match["rate"]), doc.text[start:stop].strip())
    return None


def _text(node) -> str:
    """Extract nonempty text lines and replace the Unicode replacement character."""
    return "\n".join(line.strip() for line in node.get_text("\n").splitlines() if line.strip()).replace("�", "'")


def mpc_doc(date: str, bps: int, repo: float, prid: int, fetched_at: str) -> Document:
    """Build a document for one RBI monetary policy statement from its press-release page."""
    r = get(PAGE.format(prid))
    soup = BeautifulSoup(r.content, "lxml")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    cells = [td for td in soup.find_all("td") if "repo rate" in td.get_text(" ", strip=True).lower()]
    body = _text(min(cells, key=lambda td: len(td.get_text())))
    verb = "raised to" if bps > 0 else "cut to" if bps < 0 else "left unchanged at"
    return Document(
        doc_id=f"rbi-{prid}",
        kind=Kind.MACRO,
        date=dt.date.fromisoformat(date),
        company=None,
        source="RBI",
        author="Reserve Bank of India",
        title=f"Monetary Policy Statement, {date}: policy repo rate {verb} {repo:.2f}%",
        text=body,
        meta={
            "url": PAGE.format(prid),
            "fetched_at": fetched_at,
            "repo_bps": bps,
            "repo_rate_after": repo,
            "published_at": date,
            "prid": prid,
        },
    )


def feed_docs(fetched_at: str, *, require_entries: bool = False) -> list[Document]:
    """Documents for the relevant press releases in the RBI RSS feed."""
    feed = feedparser.parse(get(RSS).content)
    if require_entries and (feed.bozo or not feed.entries):
        raise RuntimeError("RBI press release feed is invalid or empty")
    docs = []
    for e in feed.entries:
        prid = re.search(r"prid=(\d+)", e.link)
        if not prid or DROP.search(e.title) or not KEEP.search(e.title):
            continue
        when = pd.Timestamp(e.published)
        when = when.tz_convert(IST) if when.tzinfo else when.tz_localize(IST)
        soup = BeautifulSoup(e.get("summary", ""), "lxml")
        docs.append(
            Document(
                doc_id=f"rbi-{prid.group(1)}",
                kind=Kind.MACRO,
                date=when.date(),
                company=None,
                source="RBI",
                author="Reserve Bank of India",
                title=e.title.strip(),
                text=_text(soup),
                meta={
                    "url": e.link,
                    "fetched_at": fetched_at,
                    "published_at": when.isoformat(),
                    "prid": int(prid.group(1)),
                },
            )
        )
    return [d for d in docs if len(d.text) > 80]


def build(companies: pd.DataFrame, days: int = 400) -> tuple[list[Document], dict]:
    """Return RBI policy statements and press releases as documents, with a fetch report."""
    fetched_at = now_iso()
    docs = [mpc_doc(*row, fetched_at) for row in MPC]
    seen = {d.doc_id for d in docs}
    docs += [d for d in feed_docs(fetched_at, require_entries=True) if d.doc_id not in seen]
    meta = {
        "source": "RBI press releases (rbi.org.in)",
        "fetched_at": fetched_at,
        "mpc_decisions": len(MPC),
        "feed_items_kept": len(docs) - len(MPC),
        "hike_reference_dates_2022_23": HIKES_2022_23,
    }
    return docs, meta
