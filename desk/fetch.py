"""`python -m desk fetch --out data`: pulls the live sources and writes the snapshot the app loads.

One file per source, so any source can be refreshed alone (`--only news`):
  companies.csv, prices.csv.gz, index.csv.gz, documents-<source>.jsonl.gz, manifest.json (fetch times, URLs, counts)."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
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

    return feed_docs(now_iso(), require_entries=True)


STEPS = ("universe", "prices", "nse", "rbi", "news")


def write_docs(path: Path, docs: list[Document]) -> None:
    """Write documents as gzipped JSON lines, sorted by date and id, with cleaned text."""
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for d in sorted(docs, key=lambda d: (d.date, d.doc_id)):
            f.write(d.model_copy(update={"title": clean(d.title), "text": clean(d.text)}).model_dump_json() + "\n")


def _file_info(path: Path) -> dict:
    """Return a file name, byte count, and SHA-256 digest."""
    b = path.read_bytes()
    return {"file": path.name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def _publish(writes: dict[Path, Callable[[Path], None]]) -> list[dict]:
    """Stage every file before replacing any archive, and restore a pair if publication fails."""
    with ExitStack() as cleanup:

        def temp(path: Path) -> Path:
            """Create a temporary staging path and register it for cleanup."""
            fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix)
            os.close(fd)
            staged = Path(name)
            cleanup.callback(staged.unlink, missing_ok=True)
            return staged

        staged, backups, replaced, files = {}, {}, [], []
        for path, write in writes.items():
            staged[path] = temp(path)
            write(staged[path])
            files.append({**_file_info(staged[path]), "file": path.name})
            if not path.exists():
                continue
            shutil.copymode(path, staged[path])
            if len(writes) > 1:
                backups[path] = temp(path)
                shutil.copy(path, backups[path])
        try:
            for path, new in staged.items():
                os.replace(new, path)
                replaced.append(path)
        except OSError:
            for path in reversed(replaced):
                if path in backups:
                    os.replace(backups[path], path)
                else:
                    path.unlink()
            raise
        return files


def fetch(out: str | Path, only: list[str] | None = None, period: str = "5y", days: int = 400) -> dict:
    """Fetch the selected data sources into a data folder and update its manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    only = list(only or STEPS)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}

    def run(step: str, fn) -> None:
        """Run a selected fetch step and record its success or failure."""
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
        """Fetch and publish the company universe; reject an empty result."""
        from .sources.universe import fetch_universe

        uni, meta = fetch_universe()
        if uni.empty:
            raise ValueError("universe returned no companies")
        files = _publish({out / "companies.csv": lambda path: uni.to_csv(path, index=False)})
        return {**meta, "files": files}

    def prices() -> dict:
        """Fetch and publish company prices and index data."""
        from .sources.prices import fetch_prices

        px, nifty, meta = fetch_prices(list(companies()["company"]), period=period)
        files = _publish(
            {out / "prices.csv.gz": lambda path: px.to_csv(path, index=False), out / "index.csv.gz": nifty.to_csv}
        )
        return {**meta, "files": files}

    def companies() -> pd.DataFrame:
        """Read the fetched company list as strings."""
        return pd.read_csv(out / "companies.csv", dtype=str)

    def docs_step(name: str, build) -> dict:
        """Fetch and publish documents, rejecting empty or wholly failed feeds."""
        docs, meta = build(companies(), days=days)
        if not docs:
            raise ValueError(f"{name} returned no documents")
        if failed := meta.get("failed_symbols"):
            raise ValueError(f"{name} failed to fetch filings for {', '.join(sorted(failed))}")
        feeds = meta.get("feed_status", {})
        if feeds and all(status != "ok" for status in feeds.values()):
            raise ValueError(f"{name} failed to fetch every feed")
        files = _publish({out / f"documents-{name}.jsonl.gz": lambda path: write_docs(path, docs)})
        return {**meta, "docs": len(docs), "files": files}

    def nse() -> dict:
        """Fetch and publish NSE filing documents."""
        from .sources.nse import build

        return docs_step("nse", build)

    def rbi() -> dict:
        """Fetch and publish RBI documents."""
        from .sources.rbi import build

        return docs_step("rbi", build)

    def news() -> dict:
        """Fetch and publish news documents."""
        from .sources.news import build

        return docs_step("news", build)

    run("universe", universe)
    run("prices", prices)
    run("nse", nse)
    run("rbi", rbi)
    run("news", news)
    latest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}  # another fetch may have written
    latest.update({k: manifest[k] for k in only if k in manifest})
    _publish({mpath: lambda path: path.write_text(json.dumps(latest, indent=1), encoding="utf-8")})
    return latest
