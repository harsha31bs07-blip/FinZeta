"""`python -m desk fetch --out data`: pulls the live sources and writes the snapshot the app loads.

One file per source, so any source can be refreshed alone (`--only news`):
  companies.csv, prices.csv.gz, index.csv.gz, documents-<source>.jsonl.gz, manifest.json (fetch times, URLs, counts)."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from .schemas import Document
from .sources import clean, now_iso

log = logging.getLogger(__name__)


def live_check(company: str | None) -> list[Document]:
    """Fresh official documents for the verify-first step: the company's NSE filings, or RBI's latest releases."""
    if company:
        from .sources.nse import live_filings

        return live_filings(company)
    from .sources.rbi import feed_docs

    return feed_docs(now_iso())


STEPS = ("universe", "prices", "nse", "rbi", "news")


def write_docs(path: Path, docs: list[Document]) -> None:
    """Write documents as gzipped JSON lines, sorted by date and id, with cleaned text."""
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for d in sorted(docs, key=lambda d: (d.date, d.doc_id)):
            f.write(d.model_copy(update={"title": clean(d.title), "text": clean(d.text)}).model_dump_json() + "\n")


def _file_info(path: Path) -> dict:
    b = path.read_bytes()
    return {"file": path.name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def fetch(out: str | Path, only: list[str] | None = None, period: str = "5y", days: int = 400) -> dict:
    """Fetch the selected data sources into a data folder and update its manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    only = list(only or STEPS)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}

    def run(step: str, fn) -> None:
        if step not in only:
            return
        log.info("[fetch] %s ...", step)
        try:
            meta = fn()
            manifest[step] = {**meta, "ok": True}
            log.info("[fetch] %s ok: %s", step, json.dumps({k: v for k, v in meta.items() if k in ("rows", "docs")}))
        except Exception as e:  # one failing source must not lose the others; the old file stays
            manifest[step] = {
                "ok": False,
                "error": f"{type(e).__name__}: {e}"[:300],
                "failed_at": now_iso(),
                **{k: v for k, v in manifest.get(step, {}).items() if k in ("files", "fetched_at")},
            }
            log.exception("[fetch] %s FAILED: %s", step, e)

    def universe() -> dict:
        from .sources.universe import fetch_universe

        uni, meta = fetch_universe()
        uni.to_csv(out / "companies.csv", index=False)
        return {**meta, "files": [_file_info(out / "companies.csv")]}

    def prices() -> dict:
        from .sources.prices import fetch_prices

        px, nifty, meta = fetch_prices(list(companies()["company"]), period=period)
        px.to_csv(out / "prices.csv.gz", index=False)
        nifty.to_csv(out / "index.csv.gz")
        return {**meta, "files": [_file_info(out / "prices.csv.gz"), _file_info(out / "index.csv.gz")]}

    def companies() -> pd.DataFrame:
        return pd.read_csv(out / "companies.csv", dtype=str)

    def docs_step(name: str, build) -> dict:
        docs, meta = build(companies(), days=days)
        path = out / f"documents-{name}.jsonl.gz"
        write_docs(path, docs)
        return {**meta, "docs": len(docs), "files": [_file_info(path)]}

    def nse() -> dict:
        from .sources.nse import build

        return docs_step("nse", build)

    def rbi() -> dict:
        from .sources.rbi import build

        return docs_step("rbi", build)

    def news() -> dict:
        from .sources.news import build

        return docs_step("news", build)

    run("universe", universe)
    run("prices", prices)
    run("nse", nse)
    run("rbi", rbi)
    run("news", news)
    latest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}  # another fetch may have written
    latest.update({k: manifest[k] for k in only if k in manifest})
    mpath.write_text(json.dumps(latest, indent=1), encoding="utf-8")
    return latest
