"""Check feed submissions against the official record."""

from __future__ import annotations

import datetime as dt
import math
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

from . import guard
from .schemas import Document, Kind
from .sources import FETCH_DEADLINE
from .sources.rbi import BPS, PERCENT, repo_decision

_RATE = r"(?:(?:policy\s+)?repo|policy|interest) rates?"
_UP, _DOWN = r"(?:hik\w+|rais\w*|increas\w*|lift\w*)", r"(?:cut[s]?|reduc\w*|lower\w*|decreas\w*|slash\w*|trim\w*)"
_HOLD = r"(?:unchanged|retain\w*|kept|keeps?|maintain\w*|status quo|holds?|held)"
_DIRECTIONS = {
    key: re.compile(rf"(?:\b{verb}\b[^.!?;]{{0,60}}\b{_RATE}\b|\b{_RATE}\b[^.!?;]{{0,60}}\b{verb}\b)", re.I)
    for key, verb in (("hike", _UP), ("cut", _DOWN), ("hold", _HOLD))
}
# What a news headline says when it drops the word "repo rate": "hikes rates", "raises key lending rate",
# "hikes repo", "a 50 bp rate hike", "a 50 bps hike".
_TARGET = r"(?:(?:the|its)\s+)?(?:(?:key|benchmark|lending|main|short-term|policy|interest)\s+){0,2}(?:rates?|repo)\b"
_SHORTHAND = {
    "hike": re.compile(
        rf"\b{_UP}\s+{_TARGET}|\brates?\s+(?:hike|rise|increase)s?\b"
        r"|\b(?:bps?|basis points?)\s+(?:rate\s+)?(?:hike|rise)s?\b",
        re.I,
    ),
    "cut": re.compile(
        rf"\b{_DOWN}\s+{_TARGET}|\brates?\s+(?:cut|reduction|decrease)s?\b"
        r"|\b(?:bps?|basis points?)\s+(?:rate\s+)?cuts?\b",
        re.I,
    ),
}
_NUM = re.compile(r"(?<!\w)[+−-]?\d+(?:\.\d+)?")
_VALUE = re.compile(rf"(?P<value>{_NUM.pattern})\s*(?:(?P<bps>{BPS})|{PERCENT})", re.I)
# "by 0.5%" or "by 0.5 percentage points" is the size of a move (50 bps), not a rate level.
_POINTS = re.compile(rf"\bby\s+(?P<value>{_NUM.pattern})\s*(?:{PERCENT}|percentage points?\b|pp\b)", re.I)
_NON_DECISION = re.compile(r"\b(?:if|not|never|might|could|would|should|may)\b", re.I)
_MONTH = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?"
    r"|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_DATE_FORMS = (
    rf"\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{4}}|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})\s+\d{{4}}|"
    rf"(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|today|yesterday|tomorrow"
)
_DATE = re.compile(rf"\b(?:{_DATE_FORMS})\b", re.I)
# A rate decision may be dated without its year ("December 4", "4th Dec"). Filings keep the stricter forms.
_RATE_DATE = re.compile(
    rf"\b(?:{_DATE_FORMS}|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})|(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?)\b",
    re.I,
)
# Vote splits ("4-2") and stand-alone years ("since 2023") say nothing about the decision itself: they are
# left unchecked and reported, instead of blocking the match as an unexplained number.
_VOTE_WORD = re.compile(r"\b(?:vot\w*|majority|split|dissent\w*|members?)\b", re.I)
_TALLY = re.compile(r"(?<![\w.])\d{1,2}\s*[-:]\s*\d{1,2}(?!\w|\.\d)")
_YEAR = re.compile(r"(?<![\w.])(?:19|20)\d{2}(?!\w|\.\d)")
_RBI_NAME = re.compile(r"\b(?:RBI|Reserve Bank(?: of India)?|MPC|Monetary Policy Committee)\b", re.I)
_RBI_OR_REPO = re.compile(rf"{_RBI_NAME.pattern}|\brepo\b", re.I)
_OTHER_BANK = re.compile(
    r"\b(?:Fed|FOMC|Federal Reserve|ECB|European Central Bank|Bank of England|BoE|BoJ|Bank of Japan|PBoC"
    r"|People's Bank of China|Bank of Canada|RBA|RBNZ|SNB)\b",
    re.I,
)
_FILING_PREFIX = re.compile(
    r"^(?:(?:filing|exchange filing|nse filing|announcement)\s*:\s*|"
    r"(?:as of|on|dated)\s*[,.:]?\s*)+",
    re.I,
)


@dataclass(frozen=True)
class OfficialMatch:
    """An official record that matches a live item, with the matching quote."""

    doc: Document
    quote: str
    historical: bool = False
    unchecked: tuple[str, ...] = ()


def live_deadline() -> float:
    """Return the monotonic deadline for one feed verification."""
    seconds = float(os.environ.get("DESK_LIVE_DEADLINE", "15"))
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("DESK_LIVE_DEADLINE must be a finite number of seconds")
    return time.monotonic() + seconds


def fetch_official(
    fetch: Callable[[str | None], list[Document]], company: str | None, deadline: float, slots: threading.Semaphore
) -> list[Document]:
    """Bound the caller's wait even when DNS, a socket read, or an adapter ignores its timeout."""
    if time.monotonic() >= deadline:
        raise TimeoutError("Live verification deadline reached")
    if not slots.acquire(blocking=False):
        raise TimeoutError("Live source workers are busy")
    result: Future[list[Document]] = Future()

    def run() -> None:
        token = FETCH_DEADLINE.set(deadline)
        try:
            docs = fetch(company)
            if time.monotonic() >= deadline:
                raise TimeoutError("Live verification deadline reached")
            result.set_result(docs)
        except BaseException as e:
            result.set_exception(e)
        finally:
            FETCH_DEADLINE.reset(token)
            slots.release()

    try:
        threading.Thread(target=run, daemon=True).start()
    except BaseException:
        slots.release()
        raise
    return result.result(timeout=max(0, deadline - time.monotonic()))


def rate_directions(text: str) -> set[str]:
    """The policy-rate moves a text states: the strict grammar, else the headline shorthand."""
    found = {key for key, rx in _DIRECTIONS.items() if rx.search(text)}
    return found or {key for key, rx in _SHORTHAND.items() if rx.search(text)}


def is_rate_hike(d: Document) -> bool:
    """True when the document reports a policy rate hike."""
    return "hike" in rate_directions(d.title + " " + d.text)


def is_rate_item(doc: Document) -> bool:
    """True for a macro item, or for market-wide news about the repo rate or an RBI rate move."""
    if doc.kind == Kind.MACRO:
        return True
    text = doc.title + " " + doc.text
    return (
        doc.kind == Kind.NEWS
        and doc.company is None
        and bool(re.search(r"\brepo rates?\b", text, re.I) or (_RBI_OR_REPO.search(text) and rate_directions(text)))
    )


def _parse_date(text: str, as_of: dt.date) -> dt.date | None:
    for word, days in (("today", 0), ("yesterday", -1), ("tomorrow", 1)):
        if text.lower() == word:
            return as_of + dt.timedelta(days=days)
    text = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", text.lower()).replace(",", "").replace("/", "-")
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    for fmt in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):  # no year written: the latest such day not after as_of
        try:
            day = dt.datetime.strptime(f"{text} {as_of.year}", fmt).date()
            return day if day <= as_of else day.replace(year=as_of.year - 1)
        except ValueError:
            continue
    return None


def official_docs(doc: Document, pool: list[Document]) -> list[Document]:
    """The primary records that can answer this submission."""
    return [
        c
        for c in pool
        if c.tier == 1
        and (
            c.kind == Kind.MACRO and guard.normalize(c.source) in {"rbi", "reserve bank of india"}
            if is_rate_item(doc)
            else doc.company is not None and c.company == doc.company
        )
    ]


def _filing_key(text: str) -> str:
    text = _FILING_PREFIX.sub("", guard.normalize(_DATE.sub("", text)).strip(" ,.:"))
    return " ".join(re.findall(r"\w+", text))


def _verify_rate(
    doc: Document, text: str, official: list[Document], stated: dt.date | None, ambiguous_date: bool
) -> OfficialMatch | None:
    """Match a typed rate item to a recorded RBI decision: direction, size, new rate and date must all agree."""
    # A rate record can confirm a rate decision, never an allegation riding along with it.
    raw = doc.title + " " + doc.text
    if ambiguous_date or set(guard.categories(text)[0]) - {"regulator"}:
        return None
    if not _RBI_OR_REPO.search(raw) or (_OTHER_BANK.search(raw) and not _RBI_NAME.search(raw)):
        return (
            None  # a rate move that never names the RBI or the repo, or names another central bank, is not its decision
        )
    figures = _RATE_DATE.sub("", text)
    direction = sorted(rate_directions(figures))
    moves = [(round(float(m["value"].replace("−", "-")) * 100, 6), True) for m in _POINTS.finditer(figures)]
    figures = _POINTS.sub("", figures)
    rest = _VALUE.sub("", figures)
    unchecked = []
    if _VOTE_WORD.search(rest):
        unchecked += _TALLY.findall(rest)
        rest = _TALLY.sub("", rest)
    unchecked += _YEAR.findall(rest)
    rest = _YEAR.sub("", rest)
    if len(direction) != 1 or _NON_DECISION.search(figures) or _NUM.search(rest):
        return None
    values = moves + [(float(m["value"].replace("−", "-")), bool(m["bps"])) for m in _VALUE.finditer(figures)]
    decisions = [(c, decision) for c in official if (decision := repo_decision(c))]
    if stated is None:
        decisions = sorted(decisions, key=lambda pair: pair[1].date, reverse=True)[:1]
    else:
        decisions = sorted(
            ((c, d) for c, d in decisions if abs((d.date - stated).days) <= 1),
            key=lambda pair: abs((pair[1].date - stated).days),
        )
    for c, d in decisions:
        if direction[0] == d.direction and all(value == (d.bps if bps else d.rate) for value, bps in values):
            return OfficialMatch(c, d.quote, unchecked=tuple(unchecked))
    return None


def verify_official(doc: Document, pool: list[Document], as_of: dt.date | None = None) -> OfficialMatch | None:
    """Match one clean official record supplied by the caller."""
    if doc.kind == Kind.SOCIAL:
        return None
    as_of = as_of or doc.date
    cutoff = as_of
    receipt = doc.meta.get("added_live")
    if isinstance(receipt, str):
        try:
            received = dt.datetime.fromisoformat(receipt.replace("Z", "+00:00"))
        except ValueError:
            pass
        else:
            if received.tzinfo is None:
                received = received.replace(tzinfo=dt.timezone.utc)
            india = dt.timezone(dt.timedelta(hours=5, minutes=30), "Asia/Kolkata")
            # Live, the receipt day is never before the price date; the synthetic test market is dated ahead of it.
            cutoff = max(as_of, received.astimezone(india).date())
    official = [c for c in official_docs(doc, pool) if c.date <= cutoff]
    text = guard.normalize(doc.title + " " + doc.text)
    rate_item = is_rate_item(doc)
    dates = {_parse_date(m.group(), cutoff) for m in (_RATE_DATE if rate_item else _DATE).finditer(text)}
    ambiguous_date = None in dates or len(dates) > 1
    stated = next(iter(dates)) if len(dates) == 1 else doc.date if doc.date != as_of else None
    if rate_item:
        return _verify_rate(doc, text, official, stated, ambiguous_date)

    assertions = {_filing_key(s) for s in guard._STATEMENT.split(doc.text)} - {""}
    if not assertions or not any(len(s.split()) >= 3 for s in assertions):
        return None
    severe, mild = guard.categories(text)
    corroborating = set()
    if severe:
        for c in official:
            denied, affirmed = guard.official_event(doc, c, severe, mild)
            if denied:
                return None
            if affirmed:
                corroborating.add(c.doc_id)
    day = stated or cutoff
    historical = None
    for c in sorted(official, key=lambda c: abs((c.date - day).days)):
        statements = {_filing_key(s): s.strip() for s in guard._STATEMENT.split(c.text)}
        if not assertions <= statements.keys():
            continue
        quote = statements[max(assertions, key=len)]
        if (
            not ambiguous_date
            and abs((c.date - day).days) <= 1
            and abs((c.date - cutoff).days) <= 1
            and (not severe or c.doc_id in corroborating)
        ):
            return OfficialMatch(c, quote)
        if c.date < cutoff - dt.timedelta(days=1) and historical is None:
            historical = OfficialMatch(c, quote, historical=True)
    return historical
