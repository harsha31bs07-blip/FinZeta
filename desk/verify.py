"""Deterministic citation checks. A claim survives only if every citation points to an accepted passage that
contains the quoted text, and every number in the claim appears in a quote or in a cited computed metric."""
from __future__ import annotations

import re

from .guard import normalize
from .schemas import Claim, DocStatus, Metric, Screening
from .store import Store

_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
MIN_QUOTE = 12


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


def _matches(value: float, decimals: int, pool: list[float]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(abs(value) - abs(p)) <= tol for p in pool)


def check_claim(claim: Claim, store: Store, screening: dict[str, Screening],
                metrics: dict[str, Metric] | None = None) -> Claim:
    metrics = metrics or {}
    c = claim.model_copy(deep=True)
    c.verified, c.failure = False, ""
    if not c.citations and not c.metric_ids:
        c.failure = "no source"
        return c
    pool: list[float] = []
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
        pool += [v for v, _ in numbers(cit.quote)]
    for mid in c.metric_ids:
        m = metrics.get(mid)
        if m is None or m.company != c.company:
            c.failure = f"unknown metric {mid}"
            return c
        pool += [m.value, m.value * 100]
        pool += [v for v, _ in numbers(m.window)]
    for value, dec in numbers(c.text):
        if not _matches(value, dec, pool):
            c.failure = f"number {value:g} is not in any cited source"
            return c
    c.verified = True
    return c


def faithfulness(claims: list[Claim]) -> dict:
    total = len(claims)
    ok = sum(c.verified for c in claims)
    reasons: dict[str, int] = {}
    for c in claims:
        if not c.verified:
            key = re.sub(r"\S*#p\d+|\b[A-Z]?\d[\w-]*\b", "*", c.failure)
            reasons[key] = reasons.get(key, 0) + 1
    return {"claims": total, "verified": ok, "dropped": total - ok,
            "rate": round(ok / total, 3) if total else None, "drop_reasons": reasons}
