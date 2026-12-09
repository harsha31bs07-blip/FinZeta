"""Deterministic citation checks. A claim survives only if every citation points to an accepted passage that
contains the quoted text, and every number in the claim appears in a quote or in a cited computed metric."""

from __future__ import annotations

import re

from .guard import normalize
from .schemas import Claim, DocStatus, Metric, Screening
from .store import Store

_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
MIN_QUOTE = 12
# Dates are context, not figures: they are taken out before a claim's numbers are checked.
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE = re.compile(
    rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}[ -]{_MON}[ -,]*\d{{4}}\b|\b{_MON} \d{{1,2}},? \d{{4}}\b", re.I
)
_YEAR = re.compile(r"\b(?:in|of|since|from|to|by|during|for|year|fy|cy|q[1-4])\s+(?:19|20)\d{2}\b", re.I)
_DAYS = re.compile(r"(?:\s*(?:,|and|or|to|&|/|-)\s*\d+)*\s*-?\s*(?:trading\s+|calendar\s+)?(?:days?|sessions?)\b", re.I)
_UP = re.compile(
    r"\b(?:rose|rise[ns]?|rising|increase[ds]?|increasing|grew|grow(?:s|ing|th)?|gain(?:ed|s)?|"
    r"jump(?:ed|s)?|surge[ds]?|climb(?:ed|s)?|higher)\b|\bup\s+(?:by\s+)?[+-]?\d",
    re.I,
)
_DOWN = re.compile(
    r"\b(?:fell|fall(?:s|en|ing)?|decline[ds]?|declining|decrease[ds]?|decreasing|drop(?:ped|s)?|"
    r"lower|slip(?:ped|s)?|plunge[ds]?|slump(?:ed|s)?|shrank|shrink(?:s|ing)?|tumble[ds]?)\b"
    r"|\bdown\s+(?:by\s+)?[+-]?\d",
    re.I,
)
NOT_PERCENT = {"beta_60d", "volume_z", "vol_ratio"}  # not fractions: never read as a percentage
SIGNED = ("ret_", "rel_")  # metrics whose sign is a direction (a fall is negative)
_WORD = re.compile(r"[a-z]{4,}")
_GENERIC = set(
    """company companies firm group shares share stock stocks quarter quarterly year years yearly annual
period reported report reports percent cent crore crores lakh lakhs million billion rupees according statement filing
said says with from that this which were have been will into than over also about their they there after before during
while against compared total versus basis points""".split()
)
_DIR_STEMS = {
    "rose",
    "rise",
    "risen",
    "risin",
    "incre",
    "grew",
    "grow",
    "grows",
    "growi",
    "growt",
    "gain",
    "gaine",
    "gains",
    "jump",
    "jumpe",
    "jumps",
    "surge",
    "climb",
    "highe",
    "fell",
    "fall",
    "falls",
    "falle",
    "falli",
    "decli",
    "decre",
    "drop",
    "dropp",
    "drops",
    "lower",
    "slip",
    "slipp",
    "slips",
    "plung",
    "slump",
    "shran",
    "shrin",
    "tumbl",
}
# A few accounting synonyms, so a faithful paraphrase still shares a topic with its quote.
_SYN = {
    "sales": {"reven"},
    "turno": {"reven"},
    "topli": {"reven"},
    "earni": {"profi"},
    "ebitd": {"profi"},
    "incom": {"reven", "profi"},
}


def _topics(text: str) -> set[str]:
    out: set[str] = set()
    for w in _WORD.findall(text.lower()):
        s = w[:5]
        if w not in _GENERIC and s not in _DIR_STEMS:
            out |= _SYN.get(s, {s})
    return out


def _direction(text: str) -> int:
    """+1 if the text only says up, -1 if it only says down, 0 if neither or both."""
    up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
    return int(up and not down) - int(down and not up)


def numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals) for each number written in the text; commas (incl. Indian grouping) removed."""
    out = []
    for m in _NUM.findall(text):
        raw = m.replace(",", "").lstrip("+")
        if not raw or raw in "-.":
            continue
        try:
            out.append((float(raw), len(raw.split(".")[1]) if "." in raw else 0))
        except ValueError:
            continue
    return out


def matches(value: float, decimals: int, pool: list[float]) -> bool:
    """True when a number matches one in the pool to the precision it was written with."""
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(abs(value) - abs(p)) <= tol for p in pool)


def check_claim(
    claim: Claim, store: Store, screening: dict[str, Screening], metrics: dict[str, Metric] | None = None
) -> Claim:
    """Check a claim's citations and numbers against its sources; mark it verified or record why not."""
    metrics = metrics or {}
    c = claim.model_copy(deep=True)
    c.verified, c.failure = False, ""
    if not c.citations and not c.metric_ids:
        c.failure = "no source"
        return c
    pool: list[tuple[float, str]] = []  # (value, kind): "quote", "metric", or "up"/"down" for a signed return metric
    windows: list[float] = []
    claim_dir, topics = _direction(c.text), set()
    for cit in c.citations:
        p = store.passages.get(cit.passage_id)
        if p is None or p.doc_id != cit.doc_id:
            c.failure = f"cited passage {cit.passage_id} does not exist"
            return c
        sc = screening.get(cit.doc_id)
        if sc is None or sc.status != DocStatus.ACCEPTED:
            c.failure = f"cited document {cit.doc_id} was screened out ({sc.status.value if sc else 'unknown'})"
            return c
        doc = store.docs[cit.doc_id]
        if doc.company not in (None, c.company):
            c.failure = f"cited document {cit.doc_id} is about another company"
            return c
        q = normalize(cit.quote).strip(" .\"'")
        if len(q) < MIN_QUOTE or q not in normalize(p.text):
            c.failure = f"quote not found in {cit.passage_id}"
            return c
        quote_dir = _direction(cit.quote)
        if claim_dir and quote_dir and claim_dir != quote_dir:
            c.failure = (
                f"claim says {'up' if claim_dir > 0 else 'down'} but the quote in {cit.passage_id} says the opposite"
            )
            return c
        topics |= _topics(cit.quote)
        pool += [(v, "quote") for v, _ in numbers(cit.quote)]
    claim_topics = _topics(c.text)
    if c.citations and claim_topics and not claim_topics & topics:
        c.failure = "the quotes do not mention what the claim is about"
        return c
    for mid in c.metric_ids:
        m = metrics.get(mid)
        if m is None or m.company != c.company:
            c.failure = f"unknown metric {mid}"
            return c
        kind = ("up" if m.value >= 0 else "down") if m.name.startswith(SIGNED) else "metric"
        pool.append((m.value, kind))
        if m.name not in NOT_PERCENT:
            pool.append((m.value * 100, kind))
        windows += [v for v, _ in numbers(m.window.split(",")[0])]  # the window length, e.g. "20 trading days"
    text = _YEAR.sub(" ", _DATE.sub(" ", c.text))
    for mt in _NUM.finditer(text):
        parsed = numbers(mt.group())
        if not parsed:
            continue
        value, dec = parsed[0]
        tol = 0.5 * 10 ** (-dec) + 1e-9
        hits = [k for p, k in pool if abs(abs(value) - abs(p)) <= tol]
        if not hits:
            if _DAYS.match(text, mt.end()) and any(abs(value - w) <= tol for w in windows):
                continue  # "20 trading days": the length of a cited metric's window
            c.failure = f"number {value:g} is not in any cited source"
            return c
        sign = mt.group()[0]
        want = (
            "down" if sign == "-" or (sign != "+" and claim_dir < 0) else "up" if sign == "+" or claim_dir > 0 else None
        )
        if want and all(k in ("up", "down") for k in hits) and want not in hits:
            c.failure = f"number {value:g} has the opposite direction to the cited metric"
            return c
    c.verified = True
    return c


def faithfulness(claims: list[Claim]) -> dict:
    """Share of claims that passed verification, with a count of each failure reason."""
    total = len(claims)
    ok = sum(c.verified for c in claims)
    reasons: dict[str, int] = {}
    for c in claims:
        if not c.verified:
            key = re.sub(r"\S*#p\d+|\b[A-Z]?\d[\w-]*\b", "*", c.failure)
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "claims": total,
        "verified": ok,
        "dropped": total - ok,
        "rate": round(ok / total, 3) if total else None,
        "drop_reasons": reasons,
    }
