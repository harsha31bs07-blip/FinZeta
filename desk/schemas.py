"""Shared data types. Everything that crosses a module boundary is one of these."""

from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Kind(str, Enum):
    """Kinds of document the desk reads."""

    FILING = "filing"
    RESULT = "result"
    TRANSCRIPT = "transcript"
    MACRO = "macro"
    NEWS = "news"
    SOCIAL = "social"


# Trust tier comes from the channel a document arrived through, never from what its text claims.
TIER: dict[Kind, int] = {
    Kind.FILING: 1,
    Kind.RESULT: 1,
    Kind.TRANSCRIPT: 1,
    Kind.MACRO: 1,
    Kind.NEWS: 2,
    Kind.SOCIAL: 3,
}


class Document(BaseModel):
    """A source document with its provenance and trust tier."""

    doc_id: str
    kind: Kind
    date: dt.date
    company: str | None = None  # None = market-wide (macro, sector news)
    source: str = ""
    author: str | None = None
    title: str = ""
    text: str
    meta: dict = Field(default_factory=dict)

    @property
    def tier(self) -> int:
        """Channel trust. Verification links a submission to the tier-1 source."""
        if self.meta.get("added_live"):
            return max(TIER[self.kind], 2)
        return TIER[self.kind]


class Passage(BaseModel):
    """A span of a document that an agent can cite."""

    passage_id: str
    doc_id: str
    start: int
    end: int
    text: str


class DocStatus(str, Enum):
    """Outcome of screening a document."""

    ACCEPTED = "accepted"
    UNVERIFIED = "unverified"  # material claim without independent corroboration
    HYPE = "hype"  # coordinated or promotional social activity
    INJECTION = "injection"  # hidden instructions: quarantined, never shown to an agent


class Screening(BaseModel):
    """Screening result for one document, with its reasons."""

    doc_id: str
    status: DocStatus
    reasons: list[str] = Field(default_factory=list)
    origin: str = ""  # copies of one story share an origin id
    categories: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """A quote from a passage that backs a claim."""

    doc_id: str
    passage_id: str
    quote: str
    start: int | None = None
    end: int | None = None
    url: str | None = None


class Claim(BaseModel):
    """A factual claim with its citations and verification result."""

    claim_id: str = ""
    company: str
    text: str
    polarity: Literal["positive", "negative", "neutral"] = "neutral"
    materiality: int = Field(default=2, ge=1, le=3)
    citations: list[Citation] = Field(default_factory=list)
    metric_ids: list[str] = Field(default_factory=list)
    verified: bool = False
    failure: str = ""


class Metric(BaseModel):
    """A number computed from prices, citable by its id."""

    metric_id: str  # e.g. "A17:ret_20d"
    company: str
    name: str
    value: float
    formula: str
    window: str  # e.g. "close 2024-01-02..2024-02-01, 21 rows"


class View(BaseModel):
    """One analyst's stance and cited argument."""

    agent: str
    stance: Literal["up", "down", "neutral"]
    argument: str
    claim_ids: list[str] = Field(default_factory=list)
    challenge_claim_id: str = ""
    challenge: str = ""


class Forecast(BaseModel):
    """The desk's probability for one company, with the judge's reasoning."""

    company: str
    sector: str = ""
    horizon_days: int
    target: str
    p_base: float
    p_final: float
    direction: Literal["outperform", "underperform"]
    adjustment: float = 0.0
    thesis: str = ""
    decisive_claim_ids: list[str] = Field(default_factory=list)
    strongest_objection: str = ""
    what_would_change: str = ""
    views: list[View] = Field(default_factory=list)


class Position(BaseModel):
    """One holding in the paper portfolio."""

    company: str
    sector: str
    weight: float
    p_final: float
    vol: float
