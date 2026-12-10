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
from .sources.rbi import BPS, PERCENT, RepoDecision, repo_decision

_RATE = r"(?:(?:policy\s+)?repo|policy|interest) rates?"
_UP = r"(?:hik\w+|rais\w*|increas\w*|lift\w*|ups|upped)"
_DOWN = r"(?:cut[s]?|reduc\w*|lower\w*|decreas\w*|slash\w*|trim\w*)"
_HOLD = r"(?:unchanged|retain\w*|kept|keeps?|maintain\w*|status quo|holds?|held)"
_DIRECTIONS = {
    key: re.compile(rf"(?:\b{verb}\b[^.!?;]{{0,60}}\b{_RATE}\b|\b{_RATE}\b[^.!?;]{{0,60}}\b{verb}\b)", re.I)
    for key, verb in (("hike", _UP), ("cut", _DOWN), ("hold", _HOLD))
}
# What a news headline says when it drops the word "repo rate": "hikes rates", "raises key lending rate",
# "hikes repo", "a 50 bp rate hike", "a 50 bps hike".
_TARGET = r"(?:(?:the|its)\s+)?(?:(?:key|benchmark|lending|main|short-term|policy|interest)\s+){0,2}(?:rates?|repo)\b"
_REPO_TARGET = r"(?:(?:the|its)\s+)?(?:(?:benchmark|key|policy)\s+){0,2}repo(?:\s+rates?)?\b"
_REPO_UP = rf"{_REPO_TARGET}\s+(?:(?:goes|moves)\s+)?up\b"
_REPO_DOWN = rf"{_REPO_TARGET}\s+(?:(?:goes|moves)\s+)?down\b"
_SHORTHAND = {
    "hike": re.compile(
        rf"\b{_UP}\s+{_TARGET}|\brates?\s+(?:hike|rise|increase)s?\b"
        rf"|\b{BPS}\s+(?:rate\s+)?(?:hike|rise)s?\b|\b{_REPO_UP}",
        re.I,
    ),
    "cut": re.compile(
        rf"\b{_DOWN}\s+{_TARGET}|\brates?\s+(?:cut|reduction|decrease)s?\b"
        rf"|\b{BPS}\s+(?:rate\s+)?cuts?\b|\b{_REPO_DOWN}",
        re.I,
    ),
}
_NUM = re.compile(r"(?<!\w)[+−-]?\d+(?:\.\d+)?")
_RATE_PERCENT = rf"(?:{PERCENT}|pc\b)"
_VALUE = re.compile(rf"(?P<value>{_NUM.pattern})\s*(?:(?P<bps>{BPS})|{_RATE_PERCENT})", re.I)
_FROM = re.compile(rf"\bfrom\s+(?P<value>{_NUM.pattern})\s*{_RATE_PERCENT}", re.I)
# "by 0.5%" or "by 0.5 percentage points" is the size of a move (50 bps), not a rate level.
_POINTS = re.compile(rf"\bby\s+(?P<value>{_NUM.pattern})\s*(?:{_RATE_PERCENT}|percentage points?\b|pp\b)", re.I)
_NON_DECISION = re.compile(
    r"\b(?:if|not|never|might|could|would|should|may|expected to|likely to|plans? to|set to|propos\w*"
    r"|false|untrue|fake|hoax|den(?:y|ies|ied)|refut\w*|next (?:week|month|meeting|policy)|upcoming)\b",
    re.I,
)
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
# A rate decision may use dotted dates, omit the year, or identify the final day of a meeting.
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_RATE_DATE = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}"
    rf"|{_DAY}\s+(?:{_MONTH})(?:\.?\s+\d{{4}})?"
    rf"|(?:{_MONTH})\.?\s+(?:(?P<first>{_DAY})\s*(?:-|to)\s*)?{_DAY}(?:,?\s+\d{{4}})?"
    r"|(?P<relative>today|yesterday|tomorrow)|(?:in|during)\s+(?P<year>(?:19|20)\d{2}))\b",
    re.I,
)
# Vote splits ("4-2") and stand-alone years ("since 2023") say nothing about the decision itself: they are
# left unchecked and reported, instead of blocking the match as an unexplained number.
_VOTE_WORD = re.compile(r"\b(?:vot\w*|majority|split|dissent\w*|members?)\b", re.I)
_TALLY = re.compile(r"(?<![\w.])\d{1,2}\s*[-:]\s*\d{1,2}(?!\w|\.\d)")
_YEAR = re.compile(r"(?<![\w.])(?:19|20)\d{2}(?!\w|\.\d)")
_RBI_NAME = re.compile(r"\b(?:RBI|Reserve Bank of India)\b", re.I)
_REPO = re.compile(r"\brepo\b", re.I)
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
_MPC = r"(?:MPC|Monetary Policy Committee(?:\s*\(MPC\))?)"
_ACTION = rf"(?:{_UP}|{_DOWN}|{_HOLD})"
_ASSERTION = (
    rf"(?:(?:has|is|just)\s+)*(?:(?:votes?|voted)(?:\s+(?:{_TALLY.pattern}|unanimously))?\s+to\s+|"
    r"(?:decides?|decided)\s+to\s+)?"
)
_MEASURE = rf"(?:{_NUM.pattern}|(?:by|to|at|from)\s+{_NUM.pattern})"
_DECISION_TAIL = rf"(?=\s*(?:{_MEASURE}|with immediate effect\b|on\s*$|[,.!?;]|$))"
_POLICY_ASSERTION = re.compile(
    rf"{_RBI_NAME.pattern}(?:(?:'s)?\s+{_MPC})?\s+{_ASSERTION}{_ACTION}\s+"
    rf"(?:{_REPO_TARGET}(?:\s+under the liquidity adjustment facility(?:\s*\(LAF\))?)?|{_TARGET}){_DECISION_TAIL}",
    re.I,
)
_REPO_HEADLINE = re.compile(
    rf"^(?:(?:breaking|monetary policy statement)\s*[,.:][,.:\s]*)?(?:{_RBI_NAME.pattern}\s+)?"
    rf"(?:(?:{_REPO_UP}|{_REPO_DOWN}|{_REPO_TARGET}\s+(?:is\s+|was\s+)?{_ACTION}\b"
    rf"(?:\s+by\s+{_RBI_NAME.pattern})?){_DECISION_TAIL}"
    rf"|(?:{_RBI_NAME.pattern}\s+surprises with\s+a\s+)?{_NUM.pattern}\s*{BPS}\s+"
    r"(?:rate\s+)?(?:hike|rise|cut)\s*,\s*repo(?:\s+rate)?\s+(?:now\s+)?at\b)",
    re.I,
)
_INFLATION_FORECAST = re.compile(
    rf"[,;]\s*(?P<clause>(?:{_UP}|{_DOWN})\s+(?:the\s+)?inflation forecast\s+to\s+"
    rf"{_NUM.pattern}\s*{_RATE_PERCENT})[.!]?\s*$",
    re.I,
)
# A trailing remark about what the move could mean ("..., which could raise borrowing costs") is not part of the
# decision: it is reported as unchecked instead of being judged as a second rate claim.
_CONSEQUENCE = re.compile(
    r"[,;]\s*(?P<clause>(?:which|that|this|and|but)\s+(?:could|may|might|would|will|should|can|means?|is expected to|"
    r"is likely to)\b(?:[^.!?]|\.(?=\d))*)",
    re.I,
)
_OTHER_SETTER = re.compile(
    r"\b(?:sbi|state bank of india|hdfc(?: bank)?|icici(?: bank)?|axis bank|kotak(?: mahindra)?(?: bank)?|pnb|"
    r"punjab national bank|bank of baroda|canara bank|yes bank|idfc first|"
    r"(?<!reserve )(?<!central )banks?|lenders?|nbfcs?|government|govt|"
    r"centre|ministry|nabard|sebi|treasury)\b",
    re.I,
)
_OWN_RATE = re.compile(
    r"\b(?:MCLR|RLLR|EBLR|EBR|PLR|BPLR|base rate|(?:lending|deposit|loan|FD|home loan) rates?|home loans?)\b", re.I
)  # a lender's own rate change, which its own filings answer
_SENTENCE_END = re.compile(r"\.(?!\d)|[!?]")  # a decimal point ("6.00%?") does not end a sentence
# "half a percentage point", "a quarter-point" and "one and a half percentage points" are move sizes in words.
_SPELLED_POINTS = re.compile(
    r"\b(?:(?P<whole>one|two|three)\s+and\s+)?(?:an?\s+)?(?P<size>three[- ]quarters?|half|quarter)(?:\s+of)?[- ]+"
    r"(?:an?\s+)?(?:percentage[- ]+)?points?\b",
    re.I,
)
# "Repo rate raised by SBI" or "raised by 50 bps to 6% by SBI": a passive agent in the clause names who moved.
_PASSIVE_AGENT = re.compile(r"\bby\s+(?:the\s+)?(?P<who>[^\d\s,.;!?][^,.;!?]{0,40})", re.I)
_CLAUSE_END = re.compile(r"[;!?]|\.(?!\d)")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_IN_MONTH = re.compile(rf"\b(?:in|during)\s+(?P<month>{_MONTH})\b(?!\.?\s*\d{{1,2}}\b)", re.I)
# "to 50 bps" or "at 50 bps" is a level of half a percent, not the size of a move ("by 50 bps").
_LEVEL_BPS = re.compile(rf"\b(?:to|at)\s+{_NUM.pattern}\s*{BPS}", re.I)


@dataclass(frozen=True)
class OfficialMatch:
    """An official record that matches a live item, with the matching quote."""

    doc: Document
    quote: str
    historical: bool = False
    unchecked: tuple[str, ...] = ()
    date_mismatch: bool = False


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
        """Fetch live documents in a worker and deliver the result or exception."""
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
    """The policy-rate moves a text states, including headline shorthand."""
    return {key for grammar in (_DIRECTIONS, _SHORTHAND) for key, rx in grammar.items() if rx.search(text)}


def spell_points(text: str) -> str:
    """Write move sizes given in words ("half a percentage point") as basis points ("50 bps")."""
    wholes = {None: 0, "one": 100, "two": 200, "three": 300}
    sizes = {"half": 50, "quarter": 25}

    def bps(m: re.Match) -> str:
        """The basis points a spelled size stands for."""
        return f"{wholes[m['whole'] and m['whole'].lower()] + sizes.get(m['size'].lower(), 75)} bps"

    return _SPELLED_POINTS.sub(bps, text)


def _other_setter(who: str) -> bool:
    """True when a name is a lender, a ministry or a foreign central bank rather than the RBI."""
    return not _RBI_NAME.match(who) and bool(_OTHER_SETTER.match(who) or _OTHER_BANK.match(who))


def rate_setter_is_rbi(text: str) -> bool:
    """False when every rate move in the text is made by another institution ("SBI hikes its repo rate")."""
    seen = False
    for grammar in (_DIRECTIONS, _SHORTHAND):
        for rx in grammar.values():
            for m in rx.finditer(text):
                span = text[max(0, m.start() - 30) : m.end()]
                others = [*_OTHER_SETTER.finditer(span), *_OTHER_BANK.finditer(span)]
                last = max(others, key=lambda o: o.end(), default=None)
                if _RBI_NAME.search(span[last.end() :] if last else span):
                    return True  # the RBI is the one moving ("RBI hikes ..., followed by SBI")
                clause = _CLAUSE_END.split(text[m.end() :], maxsplit=1)[0]
                if last is None and not any(_other_setter(a["who"]) for a in _PASSIVE_AGENT.finditer(clause)):
                    return True
                seen = True
    return not seen


def is_rate_hike(d: Document) -> bool:
    """True when the document reports a policy rate hike."""
    return "hike" in rate_directions(d.title + " " + d.text)


def _questions(text: str) -> list[str]:
    """The sentences of a text that end in a question mark."""
    out, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        if m.group() == "?":
            out.append(text[start : m.start()])
        start = m.end()
    return out


def is_rate_item(doc: Document) -> bool:
    """Identify macro items and news or filings that report a policy-rate move."""
    if doc.kind == Kind.MACRO:
        return True
    if doc.kind not in (Kind.NEWS, Kind.FILING):
        return False
    text = doc.title + " " + doc.text
    if doc.company is not None:  # the RBI decision itself, not the company's own rate change that follows it
        return bool(
            _RBI_NAME.search(text) and _REPO.search(text) and rate_directions(text) and not _OWN_RATE.search(text)
        )
    return bool(
        re.search(r"\brepo rates?\b", text, re.I)
        or ((_RBI_NAME.search(text) or _REPO.search(text)) and rate_directions(text))
    )


def _parse_date(text: str, as_of: dt.date) -> dt.date | None:
    """Parse a date relative to as_of, choosing the latest year not after it."""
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
    """Normalize filing text into a word-based comparison key."""
    text = _FILING_PREFIX.sub("", guard.normalize(_DATE.sub("", text)).strip(" ,.:"))
    return " ".join(re.findall(r"\w+", text))


def _parse_rate_date(match: re.Match, cutoff: dt.date) -> dt.date | None:
    """Parse a rate date and reject invalid first-day range bounds."""
    text = match.group()
    if first := match["first"]:
        text = re.sub(rf"{first}\s*(?:-|to)\s*", "", text, count=1)
    text = re.sub(r"(?<=\d)\.(?=\d)", "-", text).replace(".", "")
    day = _parse_date(text, cutoff)
    if first and day and not 1 <= int(re.match(r"\d+", first).group()) <= day.day:
        return None
    return day


def _rate_figures(text: str, record: Document, decision: RepoDecision, prior: float | None) -> tuple[str, ...] | None:
    """Check the decision's figures, allowing verbatim ancillary sentences from this release."""
    record_sentences = {s.strip(" .") for s in guard._STATEMENT.split(guard.normalize(record.text))}
    figures = " ".join(
        s for s in guard._STATEMENT.split(text) if s.strip(" .") not in record_sentences or rate_directions(s)
    )
    forecast = _INFLATION_FORECAST.search(figures)
    unchecked = [forecast["clause"]] if forecast else []
    figures = _INFLATION_FORECAST.sub("", figures)
    unchecked += [m["clause"].strip() for m in _CONSEQUENCE.finditer(figures)]
    figures = _CONSEQUENCE.sub("", figures)
    if _LEVEL_BPS.search(figures):
        return None
    if rate_directions(figures) != {decision.direction} or _NON_DECISION.search(figures):
        return None
    operative = guard.normalize(decision.quote).strip(" .")
    for statement in guard._STATEMENT.split(figures):
        if rate_directions(statement) and not (
            _POLICY_ASSERTION.search(statement) or _REPO_HEADLINE.match(statement) or statement.strip(" .") == operative
        ):
            return None
    previous = [_rate_number(m["value"]) for m in _FROM.finditer(figures)]
    if previous and previous != [prior]:
        return None
    figures = _FROM.sub("", figures)
    moves = [round(_rate_number(m["value"]) * 100, 6) for m in _POINTS.finditer(figures)]
    figures = _POINTS.sub("", figures)
    rest = _VALUE.sub("", figures)
    if _VOTE_WORD.search(rest):
        unchecked += _TALLY.findall(rest)
        rest = _TALLY.sub("", rest)
    unchecked += _YEAR.findall(rest)
    rest = _YEAR.sub("", rest)
    unchecked += re.findall(r"\bunanimous\w*", figures)  # the vote is not checked against the record
    if _NUM.search(rest) or any(move != decision.bps for move in moves):
        return None
    if any(_rate_number(m["value"]) != (decision.bps if m["bps"] else decision.rate) for m in _VALUE.finditer(figures)):
        return None
    return tuple(unchecked)


def _verbatim_excerpt(text: str, record: Document, decision: RepoDecision) -> bool:
    """True when the text is a straight copy of part of this release and the copy includes its decision."""
    pasted = guard.normalize(text).strip(" .")
    return (
        len(pasted) > 40
        and guard.normalize(decision.quote).strip(" .") in pasted
        and pasted in guard.normalize(record.text)
    )


def _rate_number(value: str) -> float:
    """Convert a rate string to float, normalizing the Unicode minus sign."""
    return float(value.replace("−", "-"))


def _verify_rate(
    text: str, official: list[Document], cutoff: dt.date, fallback: dt.date | None, include_date_miss: bool
) -> OfficialMatch | None:
    """Match an asserted RBI decision and optionally report a date-only miss on the latest record."""
    decisions = sorted(
        ((c, d) for c in official if (d := repo_decision(c))), key=lambda pair: pair[1].date, reverse=True
    )
    # The release's own words verify before any paraphrase filter: a long copy may mention the Fed.
    for record, decision in decisions:
        if _verbatim_excerpt(text, record, decision):
            return OfficialMatch(record, decision.quote)
    text = spell_points(text)
    regulator = [m.group() for m in guard._SEVERE["regulator"].finditer(text)]
    if (
        _OTHER_BANK.search(text)
        or set(guard.categories(text)[0]) - {"regulator"}
        or any(not r.startswith("rbi") for r in regulator)  # only the RBI's own notice or order rides along
        or not rate_setter_is_rbi(text)
    ):
        return None
    if any(rate_directions(q) for q in _questions(text)):  # a question asserts nothing
        return None
    written = list(_RATE_DATE.finditer(text))
    dates = {_parse_rate_date(m, cutoff) for m in written if not m["year"]}
    years = {int(m["year"]) for m in written if m["year"]}
    if None in dates or len(dates) > 1 or len(years) > 1:
        return None
    stated = next(iter(dates), fallback)
    year = next(iter(years), None)
    if stated and year and stated.year != year:
        return None
    tolerance = int(bool(written) and all(m["relative"] for m in written))
    months = {_MONTHS.index(m["month"][:3].lower()) + 1 for m in _IN_MONTH.finditer(text)}  # "in November"
    figures = _FILING_PREFIX.sub("", _RATE_DATE.sub("", text).strip(" ,.:"))
    figures = re.sub(r"^\d{1,2}\.\s+", "", figures)
    near_miss = nearby_match = None
    for i, (record, decision) in enumerate(decisions):
        distance = abs((decision.date - stated).days) if stated else None
        date_matches = (
            distance <= tolerance if distance is not None else decision.date.year == year if year else i == 0
        ) and (not months or decision.date.month in months)
        if not date_matches and (i != 0 or not include_date_miss):
            continue
        prior = next((d.rate for _, d in decisions[i + 1 :] if d.date < decision.date), None)
        unchecked = _rate_figures(figures, record, decision, prior)
        if unchecked is not None:
            match = OfficialMatch(record, decision.quote, unchecked=unchecked, date_mismatch=not date_matches)
            if not date_matches:
                near_miss = match
            elif distance:
                nearby_match = nearby_match or match
            else:
                return match
    return nearby_match or near_miss


def verify_official(
    doc: Document, pool: list[Document], as_of: dt.date | None = None, *, include_rate_date_miss: bool = False
) -> OfficialMatch | None:
    """Match one clean official record supplied by the caller."""
    if doc.kind == Kind.SOCIAL:
        return None
    as_of = as_of or doc.date
    cutoff = guard.effective_event_date(doc, as_of)
    official = [c for c in official_docs(doc, pool) if c.date <= cutoff]
    text = guard.normalize(doc.title + " " + doc.text)
    fallback = doc.date if doc.date != as_of else None
    if is_rate_item(doc):
        return _verify_rate(text, official, cutoff, fallback, include_rate_date_miss)
    dates = {_parse_date(m.group(), cutoff) for m in _DATE.finditer(text)}
    ambiguous_date = None in dates or len(dates) > 1
    stated = next(iter(dates)) if len(dates) == 1 else fallback

    assertions = {_filing_key(s) for s in guard._STATEMENT.split(doc.text)} - {""}
    if not assertions or not any(len(s.split()) >= 3 for s in assertions):
        return None
    severe, mild = guard.categories(text)
    corroborating = set()
    if severe:
        for c in official:
            denied, affirmed = guard.official_event(doc, c, severe, mild, event_date=cutoff)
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
