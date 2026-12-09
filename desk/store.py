"""Splits documents into passages with stable ids and character offsets, and serves evidence per company."""
from __future__ import annotations

import re

from .schemas import Document, DocStatus, Passage, Screening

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
    return Passage(passage_id=f"{doc.doc_id}#p{i + 1}", doc_id=doc.doc_id, start=start, end=end,
                   text=doc.text[start:end])


class Store:
    def __init__(self, docs: list[Document]):
        self.docs: dict[str, Document] = {}
        self.passages: dict[str, Passage] = {}
        self.by_doc: dict[str, list[str]] = {}
        for d in docs:
            self.add(d)

    def add(self, doc: Document) -> None:
        self.docs[doc.doc_id] = doc
        ps = split_passages(doc)
        self.by_doc[doc.doc_id] = [p.passage_id for p in ps]
        for p in ps:
            self.passages[p.passage_id] = p

    def evidence(self, company: str, screening: dict[str, Screening], budget_chars: int = 14000,
                 market_docs: int = 5, market_chars: int = 3000) -> list[tuple[Document, Passage]]:
        """Accepted passages: the company's own (most trusted, then most recent first) plus the latest
        market-wide items. Screened-out documents never reach an agent."""
        def ok(d: Document) -> bool:
            s = screening.get(d.doc_id)
            return s is not None and s.status == DocStatus.ACCEPTED

        own = sorted((d for d in self.docs.values() if d.company == company and ok(d)),
                     key=lambda d: (d.tier, -d.date.toordinal()))
        market = sorted((d for d in self.docs.values() if d.company is None and ok(d)),
                        key=lambda d: -d.date.toordinal())[:market_docs]
        out = self._take(own, budget_chars - market_chars)
        out += self._take(market, market_chars)
        return out

    def _take(self, docs: list[Document], budget: int) -> list[tuple[Document, Passage]]:
        out, used = [], 0
        for d in docs:
            for pid in self.by_doc[d.doc_id]:
                p = self.passages[pid]
                if used + len(p.text) > budget:
                    return out
                out.append((d, p))
                used += len(p.text)
        return out
