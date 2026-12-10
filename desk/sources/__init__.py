"""Live data adapters. Each adapter fetches from one provider and returns canonical rows or Documents
(see desk/data.py); every Document keeps the exact fetched text plus meta.url and meta.fetched_at so a
citation can always be checked against what was actually read."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import time
from contextvars import ContextVar

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
# RBI repo-rate hikes of the 2022-23 tightening cycle (RBI's published record): event dates for the sector-sensitivity
# study only, never cited as documents. The price history reaches back to Dec 2021, so all six fall inside it.
HIKES_2022_23 = ["2022-05-04", "2022-06-08", "2022-08-05", "2022-09-30", "2022-12-07", "2023-02-08"]


_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff]")  # zero-width and direction marks, harmless in fetched text
FETCH_DEADLINE: ContextVar[float | None] = ContextVar("fetch_deadline", default=None)


def _remaining() -> float:
    """Return remaining fetch time, raising when the deadline has passed."""
    deadline = FETCH_DEADLINE.get()
    if deadline is None:
        return float("inf")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Live verification deadline reached")
    return remaining


def clean(text: str) -> str:
    """Deterministic cleaning applied once at ingest: drop zero-width marks. Hidden-character tricks in typed items
    (and invisible Unicode tag characters anywhere) are still caught by the injection scanner."""
    return _INVISIBLE.sub("", text)


def session(referer: str | None = None) -> requests.Session:
    """Return an HTTP session with browser-like headers and an optional referer."""
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-IN,en;q=0.9", "Accept": "*/*"})
    if referer:
        s.headers["Referer"] = referer
    return s


def get(url: str, s: requests.Session | None = None, retries: int = 2, timeout: int = 20, pause: float = 0.4, **kw):
    """Polite GET with a short pause and a couple of retries; raises on final failure."""
    s = s or session()
    err = None
    for attempt in range(retries + 1):
        try:
            r = s.get(url, timeout=min(timeout, _remaining()), **kw)
            time.sleep(min(pause, _remaining()))
            if r.status_code == 200:
                return r
            err = RuntimeError(f"HTTP {r.status_code} for {url}")
        except requests.RequestException as e:
            err = e
        time.sleep(min(1.5 * (attempt + 1), _remaining()))
    raise err


def doc_id(prefix: str, *parts: str) -> str:
    """Stable document id: the prefix plus a short hash of the parts."""
    return f"{prefix}-" + hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:10]


def now_iso() -> str:
    """Current time in India as ISO 8601, to the second."""
    return dt.datetime.now(IST).isoformat(timespec="seconds")
