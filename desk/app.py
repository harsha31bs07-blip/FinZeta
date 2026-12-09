"""Web app: the desk's results, every claim one click from its source passage, and the live feed."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import TARGET, CompanyResult, Desk, DeskForecast, FeedBusyError
from .schemas import Claim, DocStatus, Document, Kind
from .verify import citation_span, source_url

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="FinZeta research desk")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.state.saved = None
app.state.refreshing = False
DESK = None  # set by serve()


class FeedItem(BaseModel):
    """A feed item posted from the web form; the length limits bound untrusted input."""

    kind: Kind = Kind.NEWS
    company: str | None = None
    source: str = Field(default="judge", max_length=80)
    title: str = Field(default="", max_length=200)
    text: str = Field(min_length=10, max_length=6000)


@app.get("/")
def index():
    """Serve the web page."""
    return FileResponse(STATIC / "index.html")


def _forecast_rows(results: dict[str, CompanyResult], weights) -> list[dict]:
    rows = []
    for c, r in results.items():
        f = r.forecast
        rows.append(
            {
                "company": c,
                "sector": f.sector,
                "p": f.p_final,
                "p_base": f.p_base,
                "adj": f.adjustment,
                "direction": f.direction,
                "weight": float(weights.get(c, 0.0)),
                "headline": r.explanation.get("headline", ""),
                "error": bool(r.error),
                **({"error_detail": r.error} if r.error else {}),
            }
        )
    return rows


def _ready_desk() -> Desk:
    desk = DESK
    if desk is None:
        if app.state.refreshing:
            raise HTTPException(503, "The desk is loading", headers={"Retry-After": "2"})
        raise HTTPException(503, "The desk is unavailable")
    return desk


@app.get("/api/state")
def state(response: Response):
    """Return forecasts, portfolio, blocked items, calibration and usage for the dashboard."""
    if app.state.refreshing:
        response.headers["X-Desk-Refreshing"] = "1"
    d = DESK
    if d is None:
        if app.state.saved is not None:
            return app.state.saved[0]
        d = _ready_desk()
    with d.lock:
        if d.pending_refreshes:
            response.headers["X-Desk-Refreshing"] = "1"
        return _desk_state(d)


def _desk_state(d: Desk) -> dict:
    blocked = [
        {
            "doc_id": k,
            "status": v.status.value,
            "reasons": v.reasons,
            "kind": d.store.docs[k].kind.value,
            "company": d.store.docs[k].company,
            "date": str(d.store.docs[k].date),
            "title": d.store.docs[k].title or d.store.docs[k].text[:90],
        }
        for k, v in d.screening.items()
        if v.status != DocStatus.ACCEPTED
    ]
    return {
        "as_of": str(d.as_of.date()),
        "target": TARGET,
        "forecasts": _forecast_rows({c: d.results[c] for c in d.companies if c in d.results}, d.weights),
        "portfolio": d.portfolio,
        "calibration": d.calibration,
        "blocked": blocked,
        "feed_log": d.feed_log[-20:],
        "usage": d.llm.usage.copy(),
        "companies": d.companies,
    }


@app.get("/api/company/{company}")
def company(company: str):
    """Return one company's forecast, claims, metrics and explanation."""
    d = DESK
    if d is None and app.state.saved is not None:
        r = app.state.saved[1].get(company)
        metrics = []
    else:
        d = d or _ready_desk()
        r = d.results.get(company)
        metrics = d.metrics.get(company, [])
    if r is None:
        raise HTTPException(404, "unknown company")
    return {
        "forecast": r.forecast.model_dump(),
        "claims": [c.model_dump() for c in r.claims],
        "explanation": r.explanation,
        "metrics": [m.model_dump() for m in metrics],
        "dropped_text": r.dropped_text.copy(),
    }


@app.get("/api/passage/{passage_id:path}")
def passage(passage_id: str, quote: str | None = None):
    """Return a cited passage with its source document."""
    desk = _ready_desk()
    p = desk.store.passages.get(passage_id)
    if p is None:
        raise HTTPException(404, "unknown passage")
    d = desk.store.docs[p.doc_id]
    s = desk.screening.get(d.doc_id)
    span = citation_span(p, quote) if quote is not None else None
    return {
        "passage": p.model_dump(),
        "start": span[0] if span else None,
        "end": span[1] if span else None,
        "doc": {
            "doc_id": d.doc_id,
            "kind": d.kind.value,
            "date": str(d.date),
            "company": d.company,
            "source": d.source,
            "title": d.title,
            "text": d.text,
            "tier": d.tier,
            "url": source_url(d),
        },
        "status": s.status.value if s else None,
    }


@app.post("/api/feed")
def feed(item: FeedItem):
    """Queue a new feed item for screening and a live re-run; return the job id."""
    d = _ready_desk()
    if item.company and item.company not in d.companies:
        raise HTTPException(400, "unknown company code")
    doc = Document(
        doc_id=f"LIVE-{uuid.uuid4().hex[:6]}",
        kind=item.kind,
        date=d.as_of.date(),
        company=item.company or None,
        source=item.source,
        title=item.title,
        text=item.text,
        meta={"added_live": dt.datetime.now(dt.timezone.utc).isoformat()},
    )
    try:
        return {"job": d.start_item(doc), "doc_id": doc.doc_id}
    except FeedBusyError as e:
        return PlainTextResponse(str(e), status_code=429)


@app.get("/api/jobs/{job}")
def job(job: str):
    """Return the progress events and the result of a feed job."""
    j = _ready_desk().job_status(job)
    if j is None:
        raise HTTPException(404, "unknown job")
    return j


def _read_saved(path: Path, companies: list[str] | None) -> tuple[dict, dict[str, CompanyResult]]:
    def read(name: str):
        return json.loads((path / f"{name}.json").read_text(encoding="utf-8"))

    results = {}
    names = []
    for row in read("forecasts"):
        forecast = DeskForecast.model_validate(row["forecast"])
        c = forecast.company
        names.append(c)
        if not companies or c in companies:
            results[c] = CompanyResult(
                c,
                "",
                [Claim.model_validate(claim) for claim in row["claims"]],
                forecast,
                explanation=row["explanation"],
                dropped_text=row["dropped_text"],
                error=row.get("error", ""),
            )
    meta = read("run_meta")
    portfolio = read("portfolio") if not companies else {}
    weights = {p["company"]: p["weight"] for p in portfolio.get("positions", [])}
    return {
        "as_of": meta["as_of"],
        "target": meta.get("target", TARGET),
        "forecasts": _forecast_rows(results, weights),
        "portfolio": portfolio,
        "calibration": read("calibration"),
        "blocked": [
            {**{k: row[k] for k in ("doc_id", "status", "reasons", "kind", "company", "date")}, "title": row["doc_id"]}
            for row in read("manipulation_log")
        ],
        "feed_log": [],
        "usage": meta["llm_usage"],
        "companies": names,
    }, results


def _initialize_desk(factory: Callable[[], Desk], companies: list[str] | None) -> None:
    global DESK  # noqa: PLW0603 - publish the initialized desk once
    try:
        desk = factory()
        saved = app.state.saved
        if saved is not None and saved[0]["as_of"] == str(desk.as_of.date()):
            desk.results.update({c: r for c, r in saved[1].items() if c in desk.companies})
            desk.portfolio = saved[0]["portfolio"]
            if desk.portfolio:
                desk.weights = pd.Series({p["company"]: p["weight"] for p in desk.portfolio["positions"]}, dtype=float)
            elif desk.results:
                desk.build_portfolio()
        DESK = desk
        desk.run_all(companies, emit=lambda _message: None)
    except Exception:
        log.exception("Could not initialize or refresh the desk")
    finally:
        app.state.refreshing = False


def serve(
    desk: Desk | Callable[[], Desk],
    host: str = "0.0.0.0",
    port: int | None = None,
    *,
    saved: Path | None = None,
    companies: list[str] | None = None,
) -> None:
    """Serve the saved desk immediately, then initialize and refresh live forecasts."""
    import uvicorn

    global DESK  # noqa: PLW0603 - set the desk used by the routes
    port = int(os.environ.get("PORT", "7860")) if port is None else port
    app.state.saved = None
    app.state.refreshing = False
    if callable(desk):
        factory = desk
        DESK = None
        if saved is not None:
            try:
                app.state.saved = _read_saved(saved, companies)
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.warning("Could not read saved forecasts: %s", type(e).__name__)
        app.state.refreshing = True

        class Server(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                if self.started:
                    threading.Thread(target=_initialize_desk, args=(factory, companies), daemon=True).start()

        Server(uvicorn.Config(app, host=host, port=port)).run()
        return
    DESK = desk
    uvicorn.run(app, host=host, port=port)
