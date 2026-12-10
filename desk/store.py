"""Splits documents into passages with stable ids and character offsets, and serves evidence per company."""

from __future__ import annotations

import datetime as dt
import re

from .schemas import DocStatus, Document, Kind, Passage, Screening

PER_DOC = {Kind.RESULT: 5, Kind.TRANSCRIPT: 4}
# NSE announcement categories that say something about a company's prospects or risks; the rest (routine updates,
# appointments, address changes) are read only after these.
MATERIAL = frozenset(
    {
        "Press Release",
        "Press Release (Revised)",
        "Investor Presentation",
        "Monthly Business Updates",
        "Acquisition",
        "Amalgamation/Merger",
        "Scheme of Arrangement",
        "Sale or disposal",
        "Agreements",
        "Bagging/Receiving of orders/contracts",
        "Awarding of order(s)/contract(s)",
        "Capacity addition",
        "Product launch",
        "Commencement of commercial production/operations",
        "Credit Rating",
        "Credit Rating- New",
        "Credit Rating- Revision",
        "Credit Rating- Others",
        "Action(s) taken or orders passed",
        "Action(s) initiated or orders passed",
        "News Verification",
        "Rumour Verification - Regulation 30(11)",
        "Clarification - Financial Results",
        "Pendency of Litigation(s)/dispute(s) or the outcome impacting the Company",
        "Disclosure of material issue",
        "Disruption of Operations",
        "Strikes/Lockouts/Disturbances",
        "Dividend",
        "Buyback",
        "Public Announcement - Buyback of Shares",
        "Bonus",
        "Stock split",
        "Rights Issue",
        "Qualified Institutional Placement",
        "Offer for sale",
        "Change in Management",
        "Diversification/Disinvestment",
        "Other Restructuring",
        "Outcome of Board Meeting",
        "Resignation",
        "Resignation of Director/KMP/SMP",
        "Suspension of Trading",
        "Arrangements for strategic, technical, manufacturing, or marketing tie up",
        "Granting/withdrawal/surrender/cancellation/suspension of key licenses/ regulatory approvals",
    }
)


def _rank(d: Document, as_of: dt.date | None) -> int:
    """Reading order for official documents: results and call transcripts, then material announcements, then routine
    ones; documents older than ~3 months drop a step so a fresh routine filing beats a stale press release."""
    base = 0 if d.kind in (Kind.RESULT, Kind.TRANSCRIPT) else 1 if d.meta.get("category") in MATERIAL else 2
    age = (as_of - d.date).days if as_of else 0
    return base + (0 if age <= 90 else 1 if age <= 200 else 2)


_SENTENCE = re.compile(r"\S[^\n]*?(?:[.!?](?=\s)|$)", re.M)


def split_passages(doc: Document, max_chars: int = 600) -> list[Passage]:
    """Group sentences into passages of at most ~max_chars. Passage text is an exact slice of doc.text."""
    spans = [(m.start(), m.end()) for m in _SENTENCE.finditer(doc.text)]
    passages: list[Passage] = []
    start = end = None
    for s, e in spans:
        if start is None:
            start, end = s, e
        elif e - start > max_chars:
            passages.append(_passage(doc, len(passages), start, end))
            start, end = s, e
        else:
            end = e
    if start is not None:
        passages.append(_passage(doc, len(passages), start, end))
    return passages


def _passage(doc: Document, i: int, start: int, end: int) -> Passage:
    """Build a passage with an id and text slice from its source document."""
    return Passage(
        passage_id=f"{doc.doc_id}#p{i + 1}", doc_id=doc.doc_id, start=start, end=end, text=doc.text[start:end]
    )


class Store:
    """Documents split into citable passages, indexed by document."""

    def __init__(self, docs: list[Document]):
        """Index documents and create their passage lookup structures."""
        self.docs: dict[str, Document] = {}
        self.passages: dict[str, Passage] = {}
        self.by_doc: dict[str, list[str]] = {}
        for d in docs:
            self.add(d)

    def add(self, doc: Document) -> None:
        """Add a document and split it into passages."""
        self.docs[doc.doc_id] = doc
        ps = split_passages(doc)
        if (quote := doc.meta.get("live_quote")) and not any(quote in p.text for p in ps):
            start = doc.text.find(quote)
            if start >= 0:
                ps.append(_passage(doc, len(ps), start, start + len(quote)))
        self.by_doc[doc.doc_id] = [p.passage_id for p in ps]
        for p in ps:
            self.passages[p.passage_id] = p

    def evidence(
        self,
        company: str,
        screening: dict[str, Screening],
        budget_chars: int = 14000,
        market_docs: int = 5,
        market_chars: int = 3000,
        news_chars: int = 3000,
        as_of: dt.date | None = None,
    ) -> list[tuple[Document, Passage]]:
        """Accepted passages: the company's official documents (ranked by `_rank`), a slice of its news, and the latest
        market-wide items. Screened-out documents never reach an agent."""

        def ok(d: Document) -> bool:
            """Accept only screened, non-social documents not added live."""
            s = screening.get(d.doc_id)
            return (
                s is not None
                and s.status == DocStatus.ACCEPTED
                and d.kind != Kind.SOCIAL
                and not d.meta.get("added_live")
            )

        as_of = as_of or max((d.date for d in self.docs.values()), default=None)
        mine = [d for d in self.docs.values() if d.company == company and ok(d)]
        official = sorted(
            (d for d in mine if d.tier == 1),
            key=lambda d: ("live_quote" not in d.meta, _rank(d, as_of), -d.date.toordinal()),
        )
        reports = sorted((d for d in mine if d.tier > 1), key=lambda d: (d.tier, -d.date.toordinal()))[:10]
        wide = sorted(
            (d for d in self.docs.values() if d.company is None and ok(d)),
            key=lambda d: (d.tier, "live_quote" not in d.meta, "repo_bps" not in d.meta, -d.date.toordinal()),
        )
        market = ([d for d in wide if d.tier == 1][:2] + [d for d in wide if d.tier > 1])[:market_docs]
        out = self._take(official, budget_chars - market_chars - news_chars)
        out += self._take(reports, news_chars)
        out += self._take(market, market_chars)
        return out

    def _take(self, docs: list[Document], budget: int) -> list[tuple[Document, Passage]]:
        """A few passages per document (results get more), so one long PDF cannot crowd out the rest."""
        out, used = [], 0
        for d in docs:
            ids = self.by_doc[d.doc_id]
            if quote := d.meta.get("live_quote"):
                ids = sorted(ids, key=lambda pid: quote not in self.passages[pid].text)
            for pid in ids[: PER_DOC.get(d.kind, 3)]:
                p = self.passages[pid]
                if used + len(p.text) > budget:
                    return out
                out.append((d, p))
                used += len(p.text)
        return out
