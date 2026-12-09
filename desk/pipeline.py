"""Runs the desk end to end, and re-runs it when a new item arrives in the feed."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import agents, guard, portfolio, quant
from .data import Market
from .llm import FAST_MODEL, LLM, STRONG_MODEL
from .schemas import Claim, Document, DocStatus, Forecast, Kind
from .store import Store
from .verify import check_claim, faithfulness

HORIZON = 20
TARGET = "beats the market index over the next 20 trading days (about 4 weeks)"
LIVE_FULL = 6  # companies re-analysed in full during a live re-run; the rest refresh in the background
_HIKE = re.compile(r"(\b(hike[sd]?|rais\w*|increas\w*)\b.{0,60}\b(repo|policy|interest) rates?\b|"
                   r"\b(repo|policy|interest) rates?\b.{0,60}\b(hike[sd]?|rais\w*|increas\w*)\b)", re.I | re.S)


def is_rate_hike(d: Document) -> bool:
    return bool(_HIKE.search(d.title + " " + d.text))


@dataclass
class CompanyResult:
    company: str
    evidence_key: str
    claims: list[Claim]
    forecast: Forecast
    explanation: dict = field(default_factory=dict)
    dropped_text: list[str] = field(default_factory=list)
    error: str = ""


class Desk:
    def __init__(self, market: Market, llm: LLM, horizon: int = HORIZON, rounds: int = 2, workers: int = 4):
        self.m, self.llm, self.h, self.rounds, self.workers = market, llm, horizon, rounds, workers
        self.store = Store(market.docs)
        self.screening = guard.screen(market.docs)
        self.lock = threading.RLock()
        self.results: dict[str, CompanyResult] = {}
        self.weights = pd.Series(dtype=float)
        self.portfolio: dict = {}
        self.feed_log: list[dict] = []
        self.jobs: dict[str, dict] = {}
        self._quant()

    # ---------- numbers ----------
    def _quant(self) -> None:
        prices = self.m.prices if "volume" in self.m.prices else self.m.prices.assign(volume=0.0)
        close, vol = quant.wide(prices, "close"), quant.wide(prices, "volume")
        self.close = close
        self.idx = quant.index_series(close, self.m.index)
        self.panel = quant.feature_panel(close, vol, self.idx)
        self.labels = quant.labels(close, self.idx, self.h)
        self.oos = quant.walk_forward(self.panel, self.labels, self.h)
        self.calibration = quant.fit_shrink(self.oos)
        self.base = quant.base_forecasts(self.panel, self.labels, self.h, self.calibration["k"])
        self.as_of = self.base.attrs["as_of"]
        self.metrics = {c: quant.metrics_for(c, self.base.loc[c], close, self.as_of) for c in self.base.index}
        hikes = [d.date for d in self.m.docs if d.kind == Kind.MACRO and is_rate_hike(d)]
        self.rate_sens = portfolio.rate_sensitivity(close, self.m.sector, self.idx, hikes)
        self.backtest = portfolio.backtest(close, self.oos, self.panel, self.m.sector, self.idx, self.calibration["k"])

    @property
    def companies(self) -> list[str]:
        return list(self.base.index)

    def _evidence(self, company: str):
        ev = self.store.evidence(company, self.screening)
        key = hashlib.sha256(json.dumps([p.passage_id for _, p in ev] + [self.rounds]).encode()).hexdigest()[:16]
        return ev, key

    # ---------- one company ----------
    def analyse(self, company: str, emit=lambda msg: None) -> CompanyResult:
        ev, key = self._evidence(company)
        prev = self.results.get(company)
        if prev and prev.evidence_key == key and not prev.error:
            return prev
        row, mets = self.base.loc[company], self.metrics[company]
        metric_map = {m.metric_id: m for m in mets}
        sector = str(self.m.sector.get(company, "Unknown"))
        fc = Forecast(company=company, sector=sector, horizon_days=self.h, target=TARGET,
                      p_base=round(float(row.p_base), 4), p_final=round(float(row.p_base), 4),
                      direction="outperform" if row.p_base >= 0.5 else "underperform")
        claims: list[Claim] = []
        try:
            emit(f"{company}: research agent reads {len(ev)} accepted passages")
            claims = [check_claim(c, self.store, self.screening, metric_map)
                      for c in agents.research(self.llm, company, sector, ev, mets)]
            verified = [c for c in claims if c.verified]
            emit(f"{company}: {len(verified)}/{len(claims)} claims passed citation checks")
            views = agents.debate(self.llm, company, verified, mets, self.rounds)
            emit(f"{company}: debate - " + ", ".join(f"{v.agent.split()[0]} {v.stance}" for v in views))
            tier_of = {c.claim_id: min((self.store.docs[x.doc_id].tier for x in c.citations), default=1) for c in verified}
            j, adj = agents.judge(self.llm, company, float(row.p_base), float(row.base_rate), verified, mets, views, tier_of)
            p_final = agents.adjust(float(row.p_base), adj)
            thesis, dropped = agents.faithful_text(j.thesis, verified, mets)
            fc = fc.model_copy(update={
                "p_final": round(p_final, 4), "adjustment": adj,
                "direction": "outperform" if p_final >= 0.5 else "underperform",
                "thesis": thesis, "decisive_claim_ids": j.decisive_claim_ids,
                "strongest_objection": agents.faithful_text(j.strongest_objection, verified, mets)[0],
                "what_would_change": agents.faithful_text(j.what_would_change, verified, mets)[0],
                "views": views})
            emit(f"{company}: judge {j.lean} ({adj:+.2f} logit) -> {p_final:.0%}")
            res = CompanyResult(company, key, claims, fc, dropped_text=dropped)
        except Exception as e:  # the desk degrades to the statistical forecast rather than inventing one
            emit(f"{company}: agents failed ({type(e).__name__}); keeping the statistical forecast")
            res = CompanyResult(company, key, claims, fc, error=f"{type(e).__name__}: {e}"[:300])
        with self.lock:
            self.results[company] = res
        return res

    def explain(self, company: str) -> None:
        r = self.results[company]
        verified = [c for c in r.claims if c.verified]
        w = float(self.weights.get(company, 0.0))
        try:
            ex = agents.explain(self.llm, company, r.forecast.p_final, r.forecast.thesis, verified, w)
            plain, dropped = agents.faithful_text(ex.plain, verified, self.metrics[company])
            head, _ = agents.faithful_text(ex.headline, verified, self.metrics[company])
            r.explanation = {"headline": head or f"{r.forecast.p_final:.0%} chance to beat the index",
                             "plain": plain, "risk_note": agents.faithful_text(ex.risk_note, [], [])[0]}
            r.dropped_text += dropped
        except Exception as e:
            r.explanation = {"headline": f"{r.forecast.p_final:.0%} chance to beat the index", "plain": "",
                             "risk_note": agents.GUARDRAIL, "error": str(e)[:200]}

    # ---------- whole desk ----------
    def run_all(self, companies: list[str] | None = None, emit=print) -> None:
        names = companies or self.companies
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(lambda c: self.analyse(c, emit), names))
        self.build_portfolio()
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(self.explain, names))

    def build_portfolio(self) -> None:
        p = pd.Series({c: r.forecast.p_final for c, r in self.results.items()})
        vol = self.base["vol_20d"].reindex(p.index).fillna(0.3)
        beta = self.base["beta_60d"].reindex(p.index).fillna(1.0)
        w = portfolio.build(p, vol, self.m.sector)
        self.weights = w
        self.portfolio = {
            "as_of": str(pd.Timestamp(self.as_of).date()),
            "positions": [{"company": c, "sector": str(self.m.sector.get(c, "Unknown")), "weight": round(float(v), 4),
                           "p_final": round(float(p[c]), 4), "vol_20d": round(float(vol[c]), 4)}
                          for c, v in w.sort_values(ascending=False).items()],
            "cash": round(float(1 - w.sum()), 4),
            "checks": portfolio.checks(w, self.m.sector),
            "stress": portfolio.stress(w, beta, self.m.sector, self.rate_sens),
            "limits": portfolio.LIMITS,
            "rate_sensitivity": self.rate_sens,
            "backtest": self.backtest,
        }

    # ---------- live feed ----------
    def start_item(self, doc: Document) -> str:
        job = uuid.uuid4().hex[:10]
        self.jobs[job] = {"events": [], "done": False, "result": None}
        threading.Thread(target=self._run_item, args=(job, doc), daemon=True).start()
        return job

    def _run_item(self, job: str, doc: Document) -> None:
        events = self.jobs[job]["events"]
        emit = events.append
        try:
            self.jobs[job]["result"] = self.add_item(doc, emit)
        except Exception as e:
            emit(f"error: {type(e).__name__}: {e}")
            self.jobs[job]["result"] = {"error": str(e)}
        self.jobs[job]["done"] = True

    def add_item(self, doc: Document, emit=print) -> dict:
        with self.lock:
            dup = next((d for d in self.store.docs.values()
                        if guard.normalize(d.text) == guard.normalize(doc.text) and d.kind == doc.kind
                        and d.company == doc.company), None)
            if dup is not None:
                emit(f"duplicate of {dup.doc_id}: nothing changes")
                return {"doc_id": dup.doc_id, "duplicate": True, "changes": []}
            before_p = {c: r.forecast.p_final for c, r in self.results.items()}
            before_w = self.weights.copy()
            before_keys = {c: self._evidence(c)[1] for c in self.companies}
            old = {k: v.status for k, v in self.screening.items()}
            self.m.docs.append(doc)
            self.store.add(doc)
            self.screening = guard.screen(self.m.docs)
        s = self.screening[doc.doc_id]
        emit(f"screen: {s.status.value}" + (f" - {'; '.join(s.reasons)}" if s.reasons else ""))
        flipped = [k for k, st in old.items() if self.screening[k].status != st]
        for k in flipped:
            emit(f"re-screened {k}: {old[k].value} -> {self.screening[k].status.value}")
        affected = [c for c in self.companies if self._evidence(c)[1] != before_keys[c]]
        rate_hike = s.status == DocStatus.ACCEPTED and doc.kind == Kind.MACRO and is_rate_hike(doc)
        if rate_hike and self.rate_sens:
            emit("rate hike: past hikes in this dataset moved sectors (5-day excess return): "
                 + ", ".join(f"{k} {v:+.1%}" for k, v in sorted(self.rate_sens.items(), key=lambda x: x[1])))
        order = sorted(affected, key=lambda c: (c != doc.company,
                                                self.rate_sens.get(str(self.m.sector.get(c, "")), 0.0)
                                                if rate_hike else -abs(float(self.base.loc[c, "beta_60d"] or 1.0))))
        now, later = order[:LIVE_FULL], order[LIVE_FULL:]
        if not affected:
            emit("no accepted evidence changed: forecasts and portfolio stay exactly as they were")
        for c in now:
            self.analyse(c, emit)
        self.build_portfolio()
        for c in now:
            self.explain(c)
        changes = [{"company": c, "before": before_p.get(c), "after": self.results[c].forecast.p_final,
                    "weight_before": round(float(before_w.get(c, 0.0)), 4),
                    "weight_after": round(float(self.weights.get(c, 0.0)), 4),
                    "why": self.results[c].forecast.thesis} for c in now]
        entry = {"doc_id": doc.doc_id, "kind": doc.kind.value, "company": doc.company, "status": s.status.value,
                 "reasons": s.reasons, "re_screened": flipped, "re_analysed": now, "queued": later, "changes": changes}
        self.feed_log.append(entry)
        if later:
            emit(f"{len(later)} more companies refresh in the background")
            threading.Thread(target=self._refresh, args=(later,), daemon=True).start()
        emit("done")
        return entry

    def _refresh(self, names: list[str]) -> None:
        for c in names:
            self.analyse(c)
        self.build_portfolio()
        for c in names:
            self.explain(c)

    # ---------- outputs ----------
    def write_outputs(self, out: str | Path) -> None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        rows, full, all_claims = [], [], []
        for c in self.companies:
            r = self.results.get(c)
            if r is None:
                continue
            f = r.forecast
            rows.append({"company": c, "sector": f.sector, "target": f.target, "horizon_days": f.horizon_days,
                         "probability": f.p_final, "direction": f.direction, "p_statistical": f.p_base,
                         "agent_adjustment_logit": f.adjustment, "weight": round(float(self.weights.get(c, 0.0)), 4),
                         "decisive_claims": " ".join(f.decisive_claim_ids), "thesis": f.thesis})
            full.append({"forecast": f.model_dump(), "claims": [x.model_dump() for x in r.claims],
                         "explanation": r.explanation, "dropped_text": r.dropped_text, "error": r.error})
            all_claims += r.claims
        pd.DataFrame(rows).to_csv(out / "forecasts.csv", index=False)
        (out / "forecasts.json").write_text(json.dumps(full, indent=1, default=str), encoding="utf-8")
        pd.DataFrame(self.portfolio.get("positions", [])).to_csv(out / "portfolio.csv", index=False)
        (out / "portfolio.json").write_text(json.dumps(self.portfolio, indent=1, default=str), encoding="utf-8")
        log = [{"doc_id": k, **v.model_dump(exclude={"doc_id"}), "kind": self.store.docs[k].kind.value,
                "company": self.store.docs[k].company, "date": str(self.store.docs[k].date)}
               for k, v in self.screening.items() if v.status != DocStatus.ACCEPTED]
        (out / "manipulation_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
        (out / "citations_report.json").write_text(json.dumps(faithfulness(all_claims), indent=1), encoding="utf-8")
        (out / "calibration.json").write_text(json.dumps(self.calibration, indent=1, default=str), encoding="utf-8")
        (out / "run_meta.json").write_text(json.dumps({
            "as_of": str(pd.Timestamp(self.as_of).date()), "horizon_days": self.h, "target": TARGET,
            "companies": len(rows), "llm_usage": self.llm.usage, "debate_rounds": self.rounds,
            "models": {"fast": FAST_MODEL, "strong": STRONG_MODEL},
            "agent_errors": {c: r.error for c, r in self.results.items() if r.error}}, indent=1, default=str),
            encoding="utf-8")
