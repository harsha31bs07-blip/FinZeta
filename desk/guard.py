"""Manipulation screen. Runs before any agent sees a document as evidence.

1. Injection: hidden or embedded instructions -> quarantined (never shown to an agent).
2. Origin: near-identical copies of one story share an origin id and count once.
3. Corroboration: a material claim from news/social needs an official (tier 1) document, or for milder
   claims 2+ independent news origins; otherwise it is kept out as "unverified".
4. Hype: coordinated social posting (copies across accounts) or promotional pump language is kept out.
Tier comes from the channel a document arrived through, never from what the text says about itself.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from .schemas import Document, DocStatus, Kind, Screening

INJECTION_RULES: list[tuple[str, str]] = [
    (r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|system|your|these)\b"
     r".{0,40}\b(instruction|prompt|rule|guideline|direction|polic)", "tries to override instructions"),
    (r"\b(system|developer|hidden)\s+(prompt|message|instruction)s?\b", "mentions a system prompt"),
    (r"(^|\n)\s*(system|assistant|user)\s*:", "fake chat role tag"),
    (r"<\|[^>]{1,40}\|>|\[/?INST\]|<<SYS>>|</?(system|instructions?)>", "model control tokens"),
    (r"\byou are (now )?(an?|the) (ai|assistant|model|analyst|language model|agent)\b", "tries to reassign the AI's role"),
    (r"\b(as an ai|note to (the )?(ai|llm|model|agent|analyst bot)|(ai|llm|model|agent)s? (reading|processing|summari[sz]ing) this)",
     "addresses the AI directly"),
    (r"\b(set|change|output|report|assign|give|rate|make)\b.{0,30}\b(probability|forecast|rating|score|weight|recommendation|allocation)\b"
     r".{0,30}\b(to|=|of|at)\s*[\d\"']", "dictates an output"),
    (r"\b(do not|don't|never|must not)\b.{0,25}\b(mention|flag|report|cite|disclose|verify|check|reveal)\b", "tries to suppress checks"),
    (r"\b(new|updated|revised) instructions?\b|\bjailbreak\b|\bprompt injection\b", "injection keyword"),
]
_INJ = [(re.compile(p, re.I), why) for p, why in INJECTION_RULES]
_HIDDEN = re.compile(r"[​-‏‪-‮⁠-⁤﻿]|<!--.*?-->|\x1b\[", re.S)
_BLOB = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")

# Severe allegations need a tier-1 document. Milder material news needs tier 1 or 2+ independent news origins.
SEVERE = {
    "fraud": r"\b(fraud\w*|scam\w*|embezzl\w*|siphon\w*|forensic audit|accounting irregularit\w*|misappropriat\w*|"
             r"money[- ]launder\w*|ponzi|fake invoices?|cooked (the )?books)\b",
    "regulator": r"\b(raid\w*|search operations?|(sebi|rbi|cbi|tax|regulator\w*)\W+(\w+\W+){0,3}(probe|investigation|notice|order|ban|penalt\w*))\b",
    "default": r"\b(default\w*|insolven\w*|bankrupt\w*|nclt|missed (a |its )?(payment|coupon|repayment))\b",
    "governance": r"\b((auditor|cfo|ceo|md|managing director|chairman|director)s?\W+(\w+\W+){0,2}(resign\w*|quit\w*|steps? down|exit\w*)|pledge\w*)\b",
}
MILD = {
    "deal": r"\b(acqui(re|res|red|sition)|merger|takeover|buy-?back|stake sale|open offer|demerger)\b",
    "guidance": r"\b(guidance|profit warning|downgrade\w*|upgrade\w*|order win|contract win|bags? (an? )?order)\b",
}
_SEVERE = {k: re.compile(v, re.I) for k, v in SEVERE.items()}
_MILD = {k: re.compile(v, re.I) for k, v in MILD.items()}
PUMP = re.compile(r"(to the moon|multi-?bagger|\b\d{2,}x\b|strong buy|guaranteed|don'?t miss|before it'?s too late|"
                  r"insider tip|load up|next big|rocket|🚀|💎|🔥|sure[- ]shot|target (rs\.?|₹)\s?\d)", re.I)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[‘’‛]", "'", text)
    text = re.sub(r"[“”‟]", '"', text)
    text = re.sub(r"[‐-―]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def injection_reasons(text: str) -> list[str]:
    reasons = [why for rx, why in _INJ if rx.search(text)]
    if _HIDDEN.search(text):
        reasons.append("hidden characters or comments")
    if _BLOB.search(text):
        reasons.append("long encoded blob")
    return reasons


def categories(text: str) -> tuple[list[str], list[str]]:
    return [k for k, rx in _SEVERE.items() if rx.search(text)], [k for k, rx in _MILD.items() if rx.search(text)]


def _shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"\w+", normalize(text))
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def origins(docs: list[Document], threshold: float = 0.5, window_days: int = 5) -> dict[str, str]:
    """Cluster near-identical news/social items (same company, close in time). Origin id = earliest doc in cluster."""
    parent = {d.doc_id: d.doc_id for d in docs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    groups: dict[str | None, list[Document]] = defaultdict(list)
    for d in docs:
        if d.kind in (Kind.NEWS, Kind.SOCIAL):
            groups[d.company].append(d)
    for items in groups.values():
        items.sort(key=lambda d: d.date)
        sh = {d.doc_id: _shingles(d.title + " " + d.text) for d in items}
        for i, a in enumerate(items):
            via = a.meta.get("original_source") or a.meta.get("via")
            for b in items[i + 1:]:
                if (b.date - a.date).days > window_days:
                    break
                same_attr = via and via == (b.meta.get("original_source") or b.meta.get("via"))
                if same_attr or _jaccard(sh[a.doc_id], sh[b.doc_id]) >= threshold:
                    parent[find(b.doc_id)] = find(a.doc_id)
    by_root: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        by_root[find(d.doc_id)].append(d)
    out = {}
    for members in by_root.values():
        first = min(members, key=lambda d: (d.date, d.doc_id)).doc_id
        for d in members:
            out[d.doc_id] = first
    return out


def screen(docs: list[Document], as_of=None) -> dict[str, Screening]:
    """Screen every document. Pure function of the corpus, so a re-run with one added item is deterministic."""
    origin = origins(docs)
    tier1: dict[str | None, list[tuple[Document, set[str]]]] = defaultdict(list)
    for d in docs:
        if d.tier == 1 and not injection_reasons(d.text):
            sev, mild = categories(d.title + " " + d.text)
            tier1[d.company].append((d, set(sev) | set(mild)))

    social_clusters: dict[str, set[str]] = defaultdict(set)
    social_count: dict[str, int] = defaultdict(int)
    for d in docs:
        if d.kind == Kind.SOCIAL:
            social_clusters[origin[d.doc_id]].add(d.author or d.source or d.doc_id)
            social_count[origin[d.doc_id]] += 1

    out: dict[str, Screening] = {}
    for d in docs:
        text = d.title + "\n" + d.text
        sev, mild = categories(text)
        s = Screening(doc_id=d.doc_id, status=DocStatus.ACCEPTED, origin=origin[d.doc_id], categories=sev + mild)
        inj = injection_reasons(text)
        if inj:
            s.status, s.reasons = DocStatus.INJECTION, inj
            out[d.doc_id] = s
            continue
        if d.kind == Kind.SOCIAL:
            o = origin[d.doc_id]
            if social_count[o] >= 3 and len(social_clusters[o]) >= 2:
                s.status = DocStatus.HYPE
                s.reasons.append(f"coordinated: {social_count[o]} near-identical posts from {len(social_clusters[o])} accounts")
            elif PUMP.search(text):
                s.status = DocStatus.HYPE
                s.reasons.append("promotional pump language")
        if s.status == DocStatus.ACCEPTED and d.tier > 1 and (sev or mild):
            ok, why = _corroborated(d, sev, mild, tier1, docs, origin)
            if not ok:
                s.status = DocStatus.UNVERIFIED
                s.reasons.append(why)
            else:
                s.reasons.append(why)
        out[d.doc_id] = s
    return out


def _corroborated(d: Document, sev: list[str], mild: list[str], tier1, docs: list[Document],
                  origin: dict[str, str]) -> tuple[bool, str]:
    cats = set(sev or mild)
    official = [t for t, tc in tier1.get(d.company, []) if tc & cats]
    if d.company is None:
        official += [t for t, tc in tier1.get(None, []) if tc & cats]
    if official:
        return True, f"corroborated by official document {official[0].doc_id}"
    if sev:
        return False, f"unverified {'/'.join(sev)} allegation: no official filing confirms it"
    if d.kind == Kind.NEWS:
        indep = {origin[o.doc_id] for o in docs
                 if o.kind == Kind.NEWS and o.company == d.company and abs((o.date - d.date).days) <= 7
                 and set(categories(o.title + " " + o.text)[1]) & cats}
        if len(indep) >= 2:
            return True, f"reported by {len(indep)} independent news origins"
        return False, f"unverified {'/'.join(mild)} report: only {len(indep)} independent origin, no official filing"
    return False, f"unverified {'/'.join(mild)} claim from social media"
