"""NSE corporate announcements: the tier-1 filings, results and exchange clarifications the desk cites.

Source: the public JSON API behind nseindia.com's corporate-filings page, plus the PDFs on nsearchives.nseindia.in.
Informational, non-commercial use under the NSE Terms of Use; one cookie session, polite pauses, always with dates."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pandas as pd

from ..schemas import Document, Kind
from . import FETCH_DEADLINE, IST, get, now_iso, session

log = logging.getLogger(__name__)

HOME = "https://www.nseindia.com"
API = HOME + "/api/corporate-announcements"
# Administrative categories: no information about the business, so they never reach the evidence pool.
SKIP = {
    "Copy of Newspaper Publication",
    "Trading Window",
    "Shareholders meeting",
    "Amendment to AOA/MOA",
    "ESOP/ESOS/ESPS",
    "Record Date",
    "Allotment of Securities",
    "Disclosure under SEBI Takeover Regulations",
    "Incorporation",
    "Loss of Share Certificates",
    "Issue of Securities",
    "Certificate under SEBI (Depositories and Participants) Regulations, 2018",
}
PDF_DAYS = 60  # filings newer than this get their PDF text stored
RESULT_DAYS = 200  # results PDFs reach back about two quarters
CAP_RESULT, CAP_OTHER = 20000, 8000
_RESULT = re.compile(r"financial results?|unaudited|audited", re.I)
_LETTERHEAD = re.compile(r"\b(?:sub(?:ject)?|ref)\s*[:\-–]\s", re.I)


class _LivePdfError(OSError):
    """A live filing attachment could not be downloaded."""


class Nse:
    """Client for the NSE corporate announcements API, with a cookie handshake."""

    def __init__(self):
        self.s = session(HOME + "/companies-listing/corporate-filings-announcements")
        self._prime()

    def _prime(self) -> None:
        get(HOME, self.s, retries=1)

    def announcements(self, symbol: str, frm: dt.date, to: dt.date) -> list[dict]:
        """Return a company's announcements between two dates."""
        params = {"index": "equities", "symbol": symbol, "from_date": f"{frm:%d-%m-%Y}", "to_date": f"{to:%d-%m-%Y}"}
        try:
            return get(API, self.s, params=params).json()
        except Exception:  # cookies expire: one fresh handshake, then give up on this symbol
            self._prime()
            return get(API, self.s, params=params).json()


def clean_pdf(text: str, cap: int) -> str:
    """Tidy text extracted from a filing PDF, drop the letterhead and cap the length."""
    text = text.replace("�", "'")  # curly apostrophes in these PDFs decode to U+FFFD
    text = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    m = _LETTERHEAD.search(text[:3000])  # drop the registered-office letterhead above "Subject:"
    return (text[m.start() :] if m else text)[:cap]


def _pdf_pages(content: bytes, pages: int) -> tuple[str, int]:
    """Text of the first `pages` pages. PyMuPDF reads these filings about 20x faster than pypdf, the fallback."""
    try:
        import pymupdf

        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            return "\n".join(pdf[i].get_text() for i in range(min(pages, pdf.page_count))), pdf.page_count
    except Exception:
        from pypdf import PdfReader

        rd = PdfReader(io.BytesIO(content))
        return "\n".join((p.extract_text() or "") for p in rd.pages[:pages]), len(rd.pages)


def pdf_text(url: str, cap: int, pages: int = 12) -> tuple[str, dict]:
    """Download a filing PDF; return its cleaned text with the page count and hash."""
    try:
        r = get(url, session(), pause=0.15, timeout=40)
    except Exception as e:
        if FETCH_DEADLINE.get() is not None:
            raise _LivePdfError("NSE filing attachment unavailable") from e
        raise
    txt, n = _pdf_pages(r.content, pages)
    return clean_pdf(txt, cap), {"pdf_pages": n, "pdf_sha256": hashlib.sha256(r.content).hexdigest()}


def kind_of(desc: str, text: str) -> Kind:
    """Classify an announcement as company results, an earnings call or a filing."""
    if "Analysts/Institutional" in desc:
        return Kind.TRANSCRIPT
    if desc in ("Financial Results", "Outcome of Board Meeting") and _RESULT.search(text):
        return Kind.RESULT
    return Kind.FILING


def to_doc(x: dict, fetched_at: str) -> Document | None:
    """Turn one announcement record into a document, or None when it is skipped."""
    desc = (x.get("desc") or "").strip()
    text = (x.get("attchmntText") or "").strip()
    if not x.get("seq_id") or desc in SKIP or not text:
        return None
    if "Analysts/Institutional" in desc and not re.search(r"transcript", text, re.I):
        return None  # schedules of meetings carry no information
    when = dt.datetime.strptime(x["an_dt"], "%d-%b-%Y %H:%M:%S").replace(tzinfo=IST)
    url = x.get("attchmntFile") or None
    return Document(
        doc_id=f"nse-{x['seq_id']}",
        kind=kind_of(desc, text),
        date=when.date(),
        company=x["symbol"],
        source="NSE",
        author=x.get("sm_name"),
        title=desc,
        text=text,
        meta={
            "url": url,
            "published_at": when.isoformat(),
            "category": desc,
            "isin": x.get("sm_isin"),
            "fetched_at": fetched_at,
            "has_xbrl": bool(x.get("hasXbrl")),
            "exchange_record": "NSE corporate announcements",
        },
    )


def add_pdf(d: Document) -> Document:
    """Append the text of a filing's PDF attachment, when it has a readable one."""
    url = d.meta.get("url") or ""
    if not url.lower().endswith(".pdf"):
        return d
    try:
        txt, info = pdf_text(url, CAP_RESULT if d.kind == Kind.RESULT else CAP_OTHER)
    except _LivePdfError:
        raise
    except Exception as e:
        return d.model_copy(update={"meta": {**d.meta, "pdf_error": f"{type(e).__name__}: {e}"[:120]}})
    if len(txt) < 80:  # scanned or empty PDF: keep the exchange's own summary only
        return d.model_copy(update={"meta": {**d.meta, **info, "pdf_text": "empty"}})
    return d.model_copy(update={"text": d.text + "\n\n" + txt, "meta": {**d.meta, **info, "pdf_text": "stored"}})


def build(companies: pd.DataFrame, days: int = 400, only: list[str] | None = None) -> tuple[list[Document], dict]:
    """Fetch recent announcements for each company; return the documents and a fetch report."""
    nse, fetched_at = Nse(), now_iso()
    today = dt.datetime.now(IST).date()
    docs, failed, raw_n = [], {}, 0
    for sym in only or list(companies["company"]):
        try:
            rows = nse.announcements(sym, today - dt.timedelta(days=days), today)
        except Exception as e:
            failed[sym] = f"{type(e).__name__}: {e}"[:120]
            continue
        raw_n += len(rows)
        docs += [d for d in (to_doc(x, fetched_at) for x in rows) if d is not None]

    def age(d: Document) -> int:
        return (today - d.date).days

    want = [i for i, d in enumerate(docs) if age(d) <= PDF_DAYS or (d.kind == Kind.RESULT and age(d) <= RESULT_DAYS)]
    log.info("[nse] %d filings kept from %d; reading %d PDFs", len(docs), raw_n, len(want))
    with ThreadPoolExecutor(6) as ex:
        for n, (i, d) in enumerate(zip(want, ex.map(add_pdf, [docs[i] for i in want]), strict=True), 1):
            docs[i] = d
            if n % 100 == 0:
                log.info("[nse] %d/%d PDFs", n, len(want))
    by_kind = pd.Series([d.kind.value for d in docs]).value_counts().to_dict()
    meta = {
        "source": "NSE corporate announcements (nseindia.com API, PDFs on nsearchives.nseindia.in)",
        "fetched_at": fetched_at,
        "window_days": days,
        "raw_items": raw_n,
        "kept": len(docs),
        "by_kind": by_kind,
        "with_pdf_text": sum(d.meta.get("pdf_text") == "stored" for d in docs),
        "pdf_errors": sum("pdf_error" in d.meta for d in docs),
        "failed_symbols": failed,
        "skipped_categories": sorted(SKIP),
    }
    return docs, meta


def live_filings(symbol: str, days: int = 30, max_pdfs: int = 6) -> list[Document]:
    """Exchange filings for one company fetched right now, newest first, PDF text for the latest few. Used to check
    a live allegation against the primary record instead of trusting the feed."""
    today, fetched = dt.datetime.now(IST).date(), now_iso()
    rows = Nse().announcements(symbol, today - dt.timedelta(days=days), today)
    docs = sorted(
        (d for d in (to_doc(x, fetched) for x in rows) if d is not None),
        key=lambda d: d.meta["published_at"],
        reverse=True,
    )
    with ThreadPoolExecutor(4) as ex:
        pdfs = [ex.submit(copy_context().run, add_pdf, d) for d in docs[:max_pdfs]]
        docs[:max_pdfs] = [pdf.result() for pdf in pdfs]
    return docs
