"""Web app: the desk's results, every claim one click from its source passage, and the live feed."""

from __future__ import annotations

import datetime as dt
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import TARGET, Desk, FeedBusyError
from .schemas import DocStatus, Document, Kind

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="FinZeta research desk")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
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


@app.get("/api/state")
def state():
    """Return forecasts, portfolio, blocked items, calibration and usage for the dashboard."""
    d = DESK
    rows = []
    for c in d.companies:
        r = d.results.get(c)
        if r is None:
            continue
        f = r.forecast
        rows.append(
            {
                "company": c,
                "sector": f.sector,
                "p": f.p_final,
                "p_base": f.p_base,
                "adj": f.adjustment,
                "direction": f.direction,
                "weight": float(d.weights.get(c, 0.0)),
                "headline": r.explanation.get("headline", ""),
                "error": bool(r.error),
            }
        )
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
        "forecasts": rows,
        "portfolio": d.portfolio,
        "calibration": d.calibration,
        "blocked": blocked,
        "feed_log": d.feed_log[-20:],
        "usage": d.llm.usage,
        "companies": d.companies,
    }


@app.get("/api/company/{company}")
def company(company: str):
    """Return one company's forecast, claims, metrics and explanation."""
    r = DESK.results.get(company)
    if r is None:
        raise HTTPException(404, "unknown company")
    return {
        "forecast": r.forecast.model_dump(),
        "claims": [c.model_dump() for c in r.claims],
        "explanation": r.explanation,
        "metrics": [m.model_dump() for m in DESK.metrics[company]],
        "dropped_text": r.dropped_text,
    }


@app.get("/api/passage/{passage_id:path}")
def passage(passage_id: str):
    """Return a cited passage with its source document."""
    p = DESK.store.passages.get(passage_id)
    if p is None:
        raise HTTPException(404, "unknown passage")
    d = DESK.store.docs[p.doc_id]
    s = DESK.screening.get(d.doc_id)
    return {
        "passage": p.model_dump(),
        "doc": {
            "doc_id": d.doc_id,
            "kind": d.kind.value,
            "date": str(d.date),
            "company": d.company,
            "source": d.source,
            "title": d.title,
            "text": d.text,
            "tier": d.tier,
        },
        "status": s.status.value if s else None,
    }


@app.post("/api/feed")
def feed(item: FeedItem):
    """Queue a new feed item for screening and a live re-run; return the job id."""
    d = DESK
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
    j = DESK.job_status(job)
    if j is None:
        raise HTTPException(404, "unknown job")
    return j


def serve(desk: Desk, host: str = "0.0.0.0", port: int | None = None) -> None:
    """Serve the web app for the given desk."""
    import uvicorn

    global DESK  # noqa: PLW0603 - one desk per process, set once at start-up (tests assign webapp.DESK directly)
    DESK = desk
    uvicorn.run(app, host=host, port=port or int(os.environ.get("PORT", "7860")))
