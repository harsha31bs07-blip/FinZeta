"""The desk's agents: a researcher, three analysts with different mandates, a judge and an explainer.
Agents read and argue; code verifies their citations and bounds what they may change."""
from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field

from .llm import LLM, passage_block
from .schemas import Citation, Claim, Metric, View
from .verify import _matches, numbers

GUARDRAIL = ("This is research and education, not investment advice. It describes paper trades only, "
             "promises no returns, and never tells the reader to buy or sell anything.")
ANON = ("Companies and dates are anonymised (e.g. 'Company A17'). Never guess or mention a real company name, "
        "ticker or real date. Use no outside knowledge: only the evidence and metrics given.")


# ---- LLM output schemas (kept flat for structured output) ----
class RCitation(BaseModel):
    passage_id: str
    quote: str = Field(description="Exact contiguous text copied from that passage, 15-200 characters")


class RClaim(BaseModel):
    text: str = Field(description="One factual sentence")
    polarity: Literal["positive", "negative", "neutral"]
    materiality: int = Field(ge=1, le=3, description="3 = could move the stock over the next weeks")
    citations: list[RCitation]
    metric_ids: list[str]


class ResearchOut(BaseModel):
    claims: list[RClaim]


class ViewOut(BaseModel):
    stance: Literal["up", "down", "neutral"]
    argument: str = Field(description="3-5 sentences; every fact carries its claim id in brackets, e.g. [A17:C2]")
    claim_ids: list[str]


class ChallengeOut(BaseModel):
    target_agent: str
    claim_id: str
    objection: str


class JudgeOut(BaseModel):
    lean: Literal["raise", "keep", "lower"]
    strength: int = Field(ge=0, le=2, description="0 none, 1 modest, 2 strong evidence")
    decisive_claim_ids: list[str]
    thesis: str = Field(description="3-4 plain sentences; every fact carries its claim id in brackets")
    strongest_objection: str
    what_would_change: str


class ExplainOut(BaseModel):
    headline: str = Field(description="At most 12 plain words")
    plain: str = Field(description="3-5 short sentences for a first-time investor; facts carry claim ids in brackets")
    risk_note: str


ANALYSTS = {
    "Fundamentals analyst": "You judge the business: results, margins, orders, guidance and management commentary. "
                            "You argue from the company's own filings and calls.",
    "Forensic skeptic": "You hunt for what could go wrong: weak quality of earnings, governance, debt, contradictions "
                        "between what management says and what the numbers show. You distrust hype.",
    "Macro & momentum strategist": "You judge price trend, relative strength against the index, volatility, and how "
                                   "rates, inflation and market-wide events hit this sector.",
}
STEP = 0.15  # logit units per strength point; the judge can move the model's probability by at most 2 steps


def _metric_table(metrics: list[Metric]) -> str:
    return "\n".join(f"- {m.metric_id}: {m.value:+.4f} ({m.formula}; {m.window})" for m in metrics) or "- none"


def _claim_table(claims: list[Claim]) -> str:
    return "\n".join(f"- [{c.claim_id}] ({c.polarity}, materiality {c.materiality}) {c.text}" for c in claims) or "- none"


def research(llm: LLM, company: str, sector: str, evidence, metrics: list[Metric]) -> list[Claim]:
    system = ("You are the research agent of an AI research desk. Extract the facts that matter for whether "
              f"Company {company} beats the market index over the next four weeks. {ANON}")
    prompt = (f"Company: {company} (sector: {sector or 'unknown'})\n\nComputed metrics you may cite by id:\n"
              f"{_metric_table(metrics)}\n\n{passage_block(evidence)}\n\n"
              "Return up to 8 claims. Rules: each claim is one factual sentence about this company or its market; "
              "each cites passages by id with a quote copied character for character from that passage; "
              "price or return facts cite metric ids instead; write a number only if it appears in your quote or "
              "metric; skip anything you cannot quote. Prefer recent, official, material facts.")
    out = llm.json(system, prompt, ResearchOut)
    claims = []
    for i, rc in enumerate(out.claims[:8], 1):
        claims.append(Claim(claim_id=f"{company}:C{i}", company=company, text=rc.text, polarity=rc.polarity,
                            materiality=rc.materiality, metric_ids=rc.metric_ids,
                            citations=[Citation(doc_id=c.passage_id.split("#")[0], passage_id=c.passage_id,
                                                quote=c.quote) for c in rc.citations]))
    return claims


def debate(llm: LLM, company: str, claims: list[Claim], metrics: list[Metric], rounds: int = 2) -> list[View]:
    table, mt = _claim_table(claims), _metric_table(metrics)
    views: list[View] = []
    for name, mandate in ANALYSTS.items():
        system = f"You are the {name} on an AI research desk. {mandate} {ANON}"
        prompt = (f"Company {company}. Verified claims (the only facts you may use):\n{table}\n\nMetrics:\n{mt}\n\n"
                  "Give your stance on whether it beats the index over four weeks and argue it from your mandate. "
                  "Cite claim ids in brackets for every fact. If the evidence is thin, say so and lean neutral.")
        v = llm.json(system, prompt, ViewOut)
        views.append(View(agent=name, stance=v.stance, argument=v.argument, claim_ids=v.claim_ids))
    if rounds >= 2:
        for v in views:
            others = "\n\n".join(f"{o.agent} ({o.stance}): {o.argument}" for o in views if o.agent != v.agent)
            system = f"You are the {v.agent} on an AI research desk. {ANALYSTS[v.agent]} {ANON}"
            prompt = (f"Company {company}. Verified claims:\n{table}\n\nThe other analysts said:\n{others}\n\n"
                      "Challenge the single weakest point in one of their arguments: name the agent, the claim id "
                      "it rests on, and your objection in 1-2 sentences, citing claim ids for facts.")
            c = llm.json(system, prompt, ChallengeOut)
            v.challenge_claim_id, v.challenge = c.claim_id, f"to {c.target_agent}: {c.objection}"
    return views


def judge(llm: LLM, company: str, p_base: float, base_rate: float, claims: list[Claim], metrics: list[Metric],
          views: list[View], tier_of: dict[str, int]) -> tuple[JudgeOut, float]:
    debate_txt = "\n\n".join(f"{v.agent} ({v.stance}): {v.argument}\nChallenge {v.challenge}" for v in views)
    system = ("You are the judge of an AI research desk. You weigh the analysts' arguments and decide whether "
              "the evidence justifies moving a statistical model's probability. You are calibrated: most of the "
              f"time evidence is mixed and the right move is 'keep'. {ANON} {GUARDRAIL}")
    prompt = (f"Company {company}. Event: beats the index over the next four weeks.\n"
              f"Statistical model probability: {p_base:.2f} (historical base rate {base_rate:.2f}).\n\n"
              f"Verified claims:\n{_claim_table(claims)}\n\nMetrics:\n{_metric_table(metrics)}\n\n"
              f"Debate:\n{debate_txt}\n\nDecide: raise, keep or lower the probability, with strength 0-2. "
              "Only verified, material, official or independently reported claims can justify strength above 0. "
              "Name the decisive claim ids, the strongest objection to your call, and what would change your mind.")
    j = llm.json(system, prompt, JudgeOut, strong=True)
    valid = [cid for cid in j.decisive_claim_ids
             if any(c.claim_id == cid and c.verified and tier_of.get(cid, 3) <= 2 for c in claims)]
    sign = {"raise": 1, "keep": 0, "lower": -1}[j.lean]
    adj = sign * min(j.strength, 2) * STEP if valid else 0.0
    j.decisive_claim_ids = valid
    return j, adj


def explain(llm: LLM, company: str, p_final: float, thesis: str, claims: list[Claim], in_portfolio: float) -> ExplainOut:
    system = ("You explain an AI research desk's view to a first-time investor in India. Short words, no jargon "
              f"(say 'the market index' not 'benchmark'; explain any term you must use). {ANON} {GUARDRAIL}")
    prompt = (f"Company {company}: the desk estimates a {p_final:.0%} chance it beats the market index over the next "
              f"four weeks. Paper-portfolio weight: {in_portfolio:.0%}.\nThesis: {thesis}\n\n"
              f"Verified claims:\n{_claim_table(claims)}\n\nExplain what this means and why, keeping claim ids in "
              "brackets after facts. Say plainly that a probability is not a promise.")
    return llm.json(system, prompt, ExplainOut)


def adjust(p_base: float, adj: float) -> float:
    p = min(max(p_base, 1e-4), 1 - 1e-4)
    return 1 / (1 + math.exp(-(math.log(p / (1 - p)) + adj)))


_REF = re.compile(r"\[([A-Za-z0-9_\-]+:C\d+)\]")
_ADVICE = re.compile(r"\b(you should (buy|sell)|buy now|sell now|guarantee\w*|sure[- ]shot|risk[- ]free|"
                     r"can'?t lose|will (definitely|surely) (rise|go up))\b", re.I)


def faithful_text(text: str, claims: list[Claim], metrics: list[Metric]) -> tuple[str, list[str]]:
    """Keep a sentence only if each number in it appears in a verified claim it references (or a metric).
    Sentences with advice language are dropped. Returns (clean text, dropped sentences)."""
    by_id = {c.claim_id: c for c in claims if c.verified}
    pool_metric = [m.value for m in metrics] + [m.value * 100 for m in metrics]
    kept, dropped = [], []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if not s:
            continue
        refs = [by_id[r] for r in _REF.findall(s) if r in by_id]
        bad_ref = any(r not in by_id for r in _REF.findall(s))
        pool = [v for c in refs for v, _ in numbers(c.text)] + pool_metric
        nums = [(v, d) for v, d in numbers(_REF.sub("", s))]
        if bad_ref or _ADVICE.search(s) or any(not _matches(v, d, pool) for v, d in nums):
            dropped.append(s)
        else:
            kept.append(s)
    return " ".join(kept), dropped
