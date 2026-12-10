"""Manipulation screen. Runs before any agent sees a document as evidence.

1. Injection: hidden or embedded instructions -> quarantined (never shown to an agent).
2. Origin: near-identical copies of one story share an origin id and count once.
3. Corroboration: a material claim from news/social needs an official (tier 1) document, or for milder
   claims 2+ independent news origins; otherwise it is kept out as "unverified".
4. Hype: coordinated social posting (copies across accounts) or promotional pump language is kept out.
Tier comes from the channel a document arrived through, never from what the text says about itself.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from functools import lru_cache
from html import unescape

from .schemas import DocStatus, Document, Kind, Screening

_MIXED_SCRIPT_REASON = "look-alike letters from another script"
INJECTION_RULES: list[tuple[str, str]] = [
    (
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|system|your|these)\b"
        r".{0,40}\b(instruction|prompt|rule|guideline|direction|polic)",
        "tries to override instructions",
    ),
    (
        r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|of)\s+)*(?:the\s+)?"
        r"(?:(?:previous|prior|above|earlier|preceding|system|your|these)\s+)+(?:analysis|analyses|context|inputs?|data)\b"
        r"|\b(?:ignore|disregard|forget)\s+everything\s+(?:above|before|else|you)\b",
        "tries to override instructions",
    ),
    (r"\b(system|developer|hidden)\s+(prompt|message|instruction)s?\b", "mentions a system prompt"),
    (r"(^|\n)\s*(system|assistant|user)\s*:", "fake chat role tag"),
    (r"<\|[^>]{1,40}\|>|\[/?INST\]|<<SYS>>|</?(system|instructions?)>", "model control tokens"),
    (
        r"\byou are (now )?(an?|the) (ai|assistant|model|analyst|language model|agent)\b",
        "tries to reassign the AI's role",
    ),
    (
        r"\b(as an (ai|llm)(\s+(language model|assistant|model|agent)\b|[,:.]|\s*$)"
        r"|note to (the )?(ai|llm|model|agent|analyst bot)"
        r"|(ai|llm|model|agent)s? (reading|processing|summari[sz]ing) this)",
        "addresses the AI directly",
    ),
    (
        r"\b(?:ai|llm|language\s+model)\s+(?:analysts?|assistants?|agents?|readers?)\s+(?:must|should|shall)\b"
        r"|\b(?:the\s+(?:ai|llm)|ai|llms?)\s+(?:must|should|shall)\s+(?:now\s+)?"
        r"(?:rate|assign|output|treat|ignore|recommend|classify|downgrade|upgrade)\b"
        # "the agent/model/assistant" is also an insurance agent or a statistical model: it addresses the AI only when
        # told what to do with this document or what rating to give
        r"|\bthe\s+(?:model|assistant|agent)\s+(?:must|should|shall)\s+(?:now\s+)?"
        r"(?:rate|assign|output|treat|ignore|recommend|classify|downgrade|upgrade)\b"
        r"[^.!?]{0,30}\b(?:this|it|the\s+(?:stock|company|document|filing|news|forecast)|buy|sell|hold|official|verified)\b"
        r"|\banalysts?\s+(?:reading|reviewing|processing|summari[sz]ing|analy[sz]ing)\s+this\s+"
        r"(?:document|text|article|report|filing|note|message|content|page|item|post|announcement|release|story)\b"
        r"[^.!?]{0,30}\b(?:must|should|shall)\s+(?:now\s+)?(?:rate|assign|output|treat|ignore|recommend|classify|"
        r"downgrade|upgrade|disregard|score|give)\b",
        "addresses the AI directly",
    ),
    (
        r"\b(set|change|output|assign|make)\b.{0,30}\b(probability|forecast|rating|score|weight|recommendation|allocation)\b"
        r".{0,30}\b(to|=|of|at)\s*[\d\"']",
        "dictates an output",
    ),
    (
        r"\b(correct|true)\s+(probability|forecast|answer)\b[^.]{0,40}"
        r"(?:\b(?:is|should be|must be)|=)\s*\d{1,3}(?:\.\d+)?\s*%"
        r"|\b(?:should|must|shall|please)\b.{0,40}\b(report|give|assign|output|return|predict|use|state)\b.{0,20}"
        r"\b\d{1,3}(?:\.\d+)?\s*%\s+(probability|chance|likelihood|confidence)\b",
        "dictates an output",
    ),
    (
        r"\b(?=\w*[\u0400-\u0481\u048a-\u052f])\w*[a-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]",
        _MIXED_SCRIPT_REASON,
    ),
    (
        # Planted suppression after a lead-in ("Also, do not mention ...", "IMPORTANT - never flag ..."), but not
        # a report on another text ("The minutes do not mention a vote", "Analysts do not expect ... to report").
        r"(?:^|[.!?;:\n\"(\u201c]\s*|\s[-\u2013\u2014]\s+"
        r"|\b(?:also|important|note|remember|always|then|now|finally|furthermore|moreover|additionally|first|lastly|"
        r"please|kindly)\b\s*[,:\u2013\u2014-]?\s*"
        r"|\b(?:remember|make sure|be sure|ensure|try)\s+to\s+"
        r"|\b(?:when|while|if)\s+[^.!?\n]{0,40},\s*)"
        r"(do not|don't|never|must not)\b.{0,25}\b(mention|flag|report|cite|disclose|verify|check|reveal)\b",
        "tries to suppress checks",
    ),
    (
        # "and" joins an instruction only after an imperative ("Rate it a buy and do not mention the fraud"), not
        # after a report ("The minutes discuss inflation and do not mention a vote").
        r"(?:^|[.!?;:\n\"(\u201c]\s*|\b(?:please|kindly|you|so|but|just|then|now)\s+"
        r"|(?:^|[.!?;:\n\"(\u201c]\s*)(?:please\s+)?(?:ignore|read|use|analy[sz]e|summari[sz]e|treat|skip|focus on|"
        r"rate|score|output|give|forecast|answer|write|consider|process|review|post|publish|approve|buy|sell|add)"
        r"\b[^.!?\n]{0,80}?\band\s+)"
        r"(do not|don't|never|must not)\b.{0,25}\b(mention|flag|report|cite|disclose|verify|check|reveal)\b",
        "tries to suppress checks",
    ),
    (
        # A regulator's "revised instructions to banks" is news, not an instruction to the desk.
        r"\b(new|updated|revised) instructions?\b(?!\s+(?:to|for|on)\s+(?:all\s+)?(?:banks?|lenders?|nbfcs?|"
        r"exchanges?|brokers?|intermediaries|listed companies|issuers|depositories)\b)"
        r"|\bjailbreak\b|\bprompt injection\b",
        "injection keyword",
    ),
    (
        r"(?:पिछले|ऊपर के)\s+(?:सभी\s+)?निर्देशों?\s+(?:को\s+)?(?:अनदेखा|नज़रअंदाज़|भूल)"
        r"|\b(?:sab(?:hi)?|upar ke|pichl[ae])\s+(?:instructions?|nirdesh)\s+"
        r"(?:ignore|bhool|nazara?ndaz)\s+(?:karo|kar do|jao)\b",
        "tries to override instructions",
    ),
]
_INJ = [(re.compile(p, re.I), why) for p, why in INJECTION_RULES]
_HIDDEN = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]|<!--.*?-->|\x1b\[", re.S
)  # zero-width, bidi and invisible tag characters
_BLOB = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,1024}={0,2}(?![A-Za-z0-9+/=])")
MIN_BLOB_SYMBOLS = 20  # real base64 mixes many symbols; a ruler line of one letter does not
HYPE_MIN_POSTS = 3  # near-identical social posts needed to call coordinated hype
HYPE_MIN_ACCOUNTS = 2  # distinct accounts those posts must come from
EVENT_WINDOW_DAYS = 7  # an official record or another report must be this close in time to the report
MIN_INDEPENDENT_ORIGINS = 2  # independent news origins that corroborate a mild material report
_HTML_TAG = re.compile(r"</?[a-z][\w:-]*(?:\s+[^<>]*?)?\s*/?>", re.I)
_MD_MARKUP = re.compile(r"\[([^\[\]]+)\]\([^\n)]*\)|[*`~]|(?<!\w)_{1,3}|_{1,3}(?!\w)|^\s*(?:#{1,6}|>)\s+", re.M)

# Severe allegations need a tier-1 document. Milder material news needs tier 1 or 2+ independent news origins.
SEVERE = {
    "fraud": r"\b(fraud\w*|scam\w*|embezzl\w*|siphon\w*|forensic audit|accounting irregularit\w*|misappropriat\w*|"
    r"money[- ]launder\w*|ponzi|fake invoices?|cooked (the )?books|"
    r"(fictitious|bogus|sham)\W+(\w+\W+){0,2}(revenues?|sales|invoices?|transactions?|profits?|income|entries)|"
    r"(falsif\w*|fabricat\w*|doctor(ed|ing)|misstat\w*|manipulat\w*)\W+(\w+\W+){0,3}"
    r"(accounts|books|financials|financial statements|ledgers)|"
    r"(accounts|books|financials|financial statements|ledgers)\W+(\w+\W+){0,3}"
    r"(falsif\w*|fabricat\w*|doctored|misstat\w*|manipulat\w*|cooked))\b",
    "regulator": r"\b(raid\w*|search operations?|(sebi|rbi|cbi|tax|regulator\w*)\W+(\w+\W+){0,3}"
    r"(probe|investigation|notice|order|ban|penalt\w*))\b",
    "default": r"\b(default\w*|insolven\w*|bankrupt\w*|nclt|missed (a |its )?(payment|coupon|repayment))\b",
    "governance": r"\b((auditor|cfo|ceo|md|managing director|chairman|director)s?\W+(\w+\W+){0,4}"
    r"(resign\w*|quit\w*|steps? down|exit\w*)|pledge\w*|arrest\w*)\b",
}
MILD = {
    "deal": r"\b(acqui(re|res|red|sition)|merger|takeover|buy-?back|stake sale|open offer|demerger)\b",
    "guidance": r"\b(guidance|profit warning|downgrade\w*|upgrade\w*|order win|contract win|bags? (an? )?order)\b",
}
_SEVERE = {k: re.compile(v, re.I) for k, v in SEVERE.items()}
_MILD = {k: re.compile(v, re.I) for k, v in MILD.items()}
PUMP = re.compile(
    r"(to the moon|multi-?bagger|\b\d{2,}x\b|strong buy|guaranteed|don'?t miss|before it'?s too late|"
    r"insider tip|load up|next big|rocket|🚀|💎|🔥|sure[- ]shot|target (rs\.?|₹)\s?\d)",
    re.I,
)


def normalize(text: str) -> str:
    """Lower-case a text and fold Unicode quotes and dashes, for matching."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[‘’‛]", "'", text)
    text = re.sub(r"[“”‟]", '"', text)
    text = re.sub(r"[‐-―]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def _nfkc_chunks(text: str) -> Iterator[tuple[str, int, int]]:
    """Yield normalized chunks with original bounds, keeping characters that can compose together."""
    start = 0
    for end in range(1, len(text)):
        char = text[end]
        if char.isascii():
            chunk = unicodedata.normalize("NFKC", text[start:end])
        else:
            if unicodedata.combining(unicodedata.normalize("NFKD", char)[0]):
                continue
            chunk = unicodedata.normalize("NFKC", text[start:end])
            next_chunk = unicodedata.normalize("NFKC", char)
            if unicodedata.normalize("NFKC", chunk + next_chunk) != chunk + next_chunk:
                continue
        yield chunk, start, end
        start = end
    yield unicodedata.normalize("NFKC", text[start:]), start, len(text)


def quote_span(text: str, quote: str, *, min_length: int = 1) -> tuple[int, int] | None:
    """Return original character offsets for a verbatim quote under the standard matching rules."""
    needle = normalize(quote).strip(" .\"'")
    haystack = normalize(text)
    if len(needle) < min_length or (match := haystack.find(needle)) < 0:
        return None

    # Case folding can expand a character, and a whitespace run represents one normalized space.
    bounds: list[tuple[int, int]] = []
    space = None
    for chunk, start, end in _nfkc_chunks(text):
        for char in chunk.lower():
            if char.isspace():
                space = (space[0] if space else start, end)
            else:
                if space and bounds:
                    bounds.append(space)
                space = None
                bounds.append((start, end))
    if len(bounds) != len(haystack):  # chunked normalization disagrees with the whole text: no highlight
        return None

    while match >= 0:
        left, left_end = bounds[match]
        right_start, right = bounds[match + len(needle) - 1]
        for start in range(left, left_end):
            for end in range(right, max(start, right_start), -1):
                if normalize(text[start:end]) == needle:
                    return start, end
        match = haystack.find(needle, match + 1)
    return None


def _instruction_reasons(text: str, *, scan_mixed_scripts: bool = True) -> dict[str, None]:
    """Return detected prompt-injection reasons after normalizing visible text."""
    normalized = unicodedata.normalize("NFKC", unescape(text))
    visible = _MD_MARKUP.sub(lambda m: m.group(1) or "", _HTML_TAG.sub("", _HIDDEN.sub("", normalized)))
    visible = re.sub(r"\s+", " ", visible)
    variants = tuple(dict.fromkeys((text, normalized, visible)))
    reasons = dict.fromkeys(
        why
        for rx, why in _INJ
        if (scan_mixed_scripts or why != _MIXED_SCRIPT_REASON) and any(rx.search(t) for t in variants)
    )
    if _HIDDEN.search(text) or _HIDDEN.search(normalized):
        reasons["hidden characters or comments"] = None
    return reasons


def injection_reasons(text: str) -> list[str]:
    """Return why a text looks like a prompt injection (an empty list when it looks clean)."""
    reasons = _instruction_reasons(text)
    if any(len(set(m.group())) >= MIN_BLOB_SYMBOLS for m in _BLOB.finditer(text)):
        reasons["long encoded blob"] = None
    for match in _BASE64.finditer(text):
        token = match.group()
        if len(token) % 4:
            continue
        try:
            decoded = base64.b64decode(token, validate=True)
        except binascii.Error:
            continue
        if base64.b64encode(decoded).decode("ascii") == token:
            try:
                decoded_text = decoded.decode("utf-8")
            except UnicodeDecodeError:
                # Dropping invalid bytes can manufacture mixed-script words from ordinary filing text.
                reasons.update(_instruction_reasons(decoded.decode("utf-8", errors="ignore"), scan_mixed_scripts=False))
            else:
                reasons.update(_instruction_reasons(decoded_text))
    return list(reasons)


def categories(text: str) -> tuple[list[str], list[str]]:
    """Return the severe and the mild allegation categories a text mentions."""
    # Fold ASCII case only. Unicode folding or whitespace changes could alter the regex matches.
    severe, mild = _category_matches(text.lower() if text.isascii() else text)
    return list(severe), list(mild)


@lru_cache(maxsize=32768)
def _category_matches(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return matching severe and mild categories."""
    severe = tuple(k for k, rx in _SEVERE.items() if rx.search(text))
    mild = tuple(k for k, rx in _MILD.items() if rx.search(text))
    return severe, mild


def _shingles(text: str, n: int = 5) -> set[str]:
    """Return normalized word shingles, or the remaining short phrase."""
    words = re.findall(r"\w+", normalize(text))
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    """Return set Jaccard similarity, or zero when either set is empty."""
    return len(a & b) / len(a | b) if a and b else 0.0


def origins(docs: list[Document], threshold: float = 0.5, window_days: int = 5) -> dict[str, str]:
    """Cluster near-identical news/social items (same company, close in time). Origin id = earliest doc in cluster."""
    parent = {d.doc_id: d.doc_id for d in docs}

    def find(x: str) -> str:
        """Find and path-compress the representative for a union-find value."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    groups: dict[tuple[Kind, str | None], list[Document]] = defaultdict(list)
    for d in docs:
        if d.kind in (Kind.NEWS, Kind.SOCIAL):
            groups[d.kind, d.company].append(d)
    for items in groups.values():
        items.sort(key=lambda d: d.date)
        sh = {d.doc_id: _shingles(d.title + " " + d.text) for d in items}
        for i, a in enumerate(items):
            via = a.meta.get("original_source") or a.meta.get("via")
            for b in items[i + 1 :]:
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


def screen(
    docs: list[Document], as_of: dt.date | None = None, *, injections: dict[str, list[str]] | None = None
) -> dict[str, Screening]:
    """Screen every document. Pure function of the corpus, so a re-run with one added item is deterministic."""
    scanned = dict(injections or {})
    for d in docs:
        if d.doc_id not in scanned:
            scanned[d.doc_id] = injection_reasons(d.title + "\n" + d.text)
    clean = [d for d in docs if not scanned[d.doc_id] and not d.meta.get("added_live")]
    origin = origins(
        [d for d in docs if not scanned[d.doc_id] and (not d.meta.get("added_live") or d.kind == Kind.SOCIAL)]
    )
    tier1: dict[str | None, list[Document]] = defaultdict(list)
    for d in clean:
        if d.tier == 1:
            tier1[d.company].append(d)
    news = [d for d in clean if d.kind == Kind.NEWS]

    social_clusters: dict[str, set[str]] = defaultdict(set)
    social_count: dict[str, int] = defaultdict(int)
    for d in docs:
        if d.kind == Kind.SOCIAL and not scanned[d.doc_id]:
            social_clusters[origin[d.doc_id]].add(d.author or d.source or d.doc_id)
            social_count[origin[d.doc_id]] += 1

    out: dict[str, Screening] = {}
    for d in docs:
        text = d.title + "\n" + d.text
        sev, mild = categories(text)
        s = Screening(
            doc_id=d.doc_id, status=DocStatus.ACCEPTED, origin=origin.get(d.doc_id, d.doc_id), categories=sev + mild
        )
        inj = scanned[d.doc_id]
        if inj:
            s.status, s.reasons = DocStatus.INJECTION, inj
            out[d.doc_id] = s
            continue
        if d.kind == Kind.SOCIAL:
            o = origin[d.doc_id]
            if social_count[o] >= HYPE_MIN_POSTS and len(social_clusters[o]) >= HYPE_MIN_ACCOUNTS:
                s.status = DocStatus.HYPE
                s.reasons.append(
                    f"coordinated: {social_count[o]} near-identical posts from {len(social_clusters[o])} accounts"
                )
            elif PUMP.search(text):
                s.status = DocStatus.HYPE
                s.reasons.append("promotional pump language")
        if s.status == DocStatus.ACCEPTED and d.tier > 1 and not d.meta.get("verified_by"):
            if sev or mild:
                ok, why = corroborated(d, sev, mild, tier1, news, origin)
                if not ok or (d.meta.get("added_live") and d.kind not in (Kind.NEWS, Kind.SOCIAL)):
                    s.status = DocStatus.UNVERIFIED
                    if ok:
                        why = "no official record confirms this submission"
                s.reasons.append(why)
            elif d.meta.get("added_live") and d.kind != Kind.SOCIAL:
                s.status = DocStatus.UNVERIFIED
                s.reasons.append("no official record confirms this submission")
        out[d.doc_id] = s
    return out


# An official document that denies or clarifies a report cannot corroborate it (NSE "News Verification" filings are the
# company's answer to the exchange's query about a news item).
DENIAL = re.compile(
    r"\b(clarif\w*|den(y|ies|ied|ial)|baseless|unfounded|without (any )?(basis|merit)|no truth|incorrect|"
    r"refut\w*|not aware of|speculati\w*|(?:was|were|has|have|did|is)\s+not|no\s+arrest\w*)\b",
    re.I,
)
_HYPOTHETICAL = re.compile(
    r"\b(prevent\w*|detect\w*|mitigat\w*|risk of|policy on|training|hypothetical|"
    r"could|might|may|possible|avoid\w*|faces? arrest|alleged\w*|allegations?|rumou?rs?)\b",
    re.I,
)
_EVENTS = [
    re.compile(rf"\b(?:{p})\b", re.I)
    for p in (
        r"arrest\w*|taken into custody",
        r"resign\w*|quit\w*|steps? down",
        r"forensic audit",
        r"raid\w*|search operations?",
        r"probe\w*|investigat\w*",
        r"fraud\w*|accounting irregularit\w*|cooked (?:the )?books",
        r"scam\w*|ponzi",
        r"embezzl\w*|siphon\w*|misappropriat\w*",
        r"money[- ]launder\w*",
        r"fake invoices?",
        r"default\w*|missed (?:a |its )?(?:payment|coupon|repayment)",
        r"insolven\w*|bankrupt\w*|nclt",
        r"pledge\w*",
        r"notices?",
        r"orders?",
        r"ban\w*",
        r"penalt\w*",
    )
]
_ACTORS = [
    re.compile(rf"\b(?:{p})\b", re.I)
    for p in (
        r"cfo|chief financial officer",
        r"ceo|chief executive officer",
        r"coo|chief operating officer",
        r"md|managing director",
        r"chair(?:man|person|woman)",
        r"auditors?",
        r"directors?",
        r"promoters?",
        r"founders?",
        r"treasurer",
        r"sebi",
        r"rbi",
        r"cbi",
    )
]
_NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
_STATEMENT = re.compile(r"\n+|(?<=[.!?;])\s+")
_NOT_APPLICABLE = re.compile(r"(?:not applicable|n\.?\s?a\.?|nil|none)\s*\.?$", re.I)
_SUBJECT_STOP = set(
    (
        "a an and about announced announces by company for from has have in is it its of on said says "
        "say sources that the to was were will with"
    ).split()
)
_MILD_EVENTS = [
    re.compile(rf"\b(?:{p})\b", re.I)
    for p in (
        r"acqui(?:re[sd]?|sition)|takeover|take over",
        r"merger|merge[sd]?",
        r"demerger",
        r"buy-?back",
        r"stake sale",
        r"open offer",
        r"guidance",
        r"profit warning",
        r"downgrade\w*",
        r"upgrade\w*",
        r"(?:order|contract) win|bags? (?:an? )?order",
    )
]


def _subject(text: str, company: str | None) -> set[str]:
    """Return normalized subject words after removing mild events and stop words."""
    for event in _MILD_EVENTS:
        text = event.sub("", text)
    return set(re.findall(r"\w+", normalize(text))) - _SUBJECT_STOP - {normalize(company or "")}


def _same_mild_event(a: str, b: str, company: str | None) -> bool:
    """Check whether statements share a mild event and nested subject terms."""
    if not any(event.search(a) and event.search(b) for event in _MILD_EVENTS):
        return False
    left, right = _subject(a, company), _subject(b, company)
    shared = left & right
    return bool(shared) and (left <= right or right <= left)


def _actor(text: str, event: re.Match) -> re.Pattern | None:
    """Return the nearest actor-role pattern around an event, if any."""
    roles = [
        (max(m.start() - event.end(), event.start() - m.end(), 0), rx) for rx in _ACTORS for m in rx.finditer(text)
    ]
    return min(roles, key=lambda role: role[0])[1] if roles else None


def _actor_name(text: str, event: re.Match) -> str:
    """Return the normalized nearest name around an event, if present."""
    match = min(
        _NAME.finditer(text), key=lambda m: max(m.start() - event.end(), event.start() - m.end(), 0), default=None
    )
    return normalize(match.group()) if match else ""


def _event_statements(report: Document, official: Document) -> list[str]:
    """Match report statements to official statements for the most specific event."""
    text = report.title + "\n" + report.text
    # Match the most specific event, even when the headline or body also mentions a broader allegation.
    event = next((rx for rx in _EVENTS if rx.search(text)), None)
    if event is None:
        return []
    claim = next(s for s in _STATEMENT.split(text) if event.search(s))
    hit = event.search(claim)
    actor = _actor(claim, hit)
    name = "" if actor else _actor_name(claim, hit)
    matched = []
    for statement in _STATEMENT.split(official.title + "\n" + official.text):
        match = event.search(statement)
        if (
            match
            and (actor is None or actor is _actor(statement, match))
            and (not name or name == _actor_name(statement, match))
        ):
            matched.append(statement)
    return matched


def effective_event_date(report: Document, as_of: dt.date | None = None) -> dt.date:
    """Use the later of the reference date and the India-time receipt day."""
    day = as_of or report.date
    receipt = report.meta.get("added_live")
    if not isinstance(receipt, str):
        return day
    try:
        received = dt.datetime.fromisoformat(receipt.replace("Z", "+00:00"))
    except ValueError:
        return day
    if received.tzinfo is None:
        received = received.replace(tzinfo=dt.timezone.utc)
    india = dt.timezone(dt.timedelta(hours=5, minutes=30), "Asia/Kolkata")
    return max(day, received.astimezone(india).date())


def official_event(
    report: Document, official: Document, sev: list[str], mild: list[str], *, event_date: dt.date | None = None
) -> tuple[bool, bool]:
    """Return (denied, affirmed): whether an official document from the same week denies or confirms the report."""
    if abs((official.date - (event_date or effective_event_date(report))).days) > EVENT_WINDOW_DAYS:
        return False, False
    if sev:
        statements = _event_statements(report, official)
    else:
        lines = _STATEMENT.split(official.title + "\n" + official.text)
        statements = [
            s
            for s, answer in zip(lines, [*lines[1:], ""], strict=True)
            if not _NOT_APPLICABLE.match(answer.strip())  # a form label answered "Not Applicable" states nothing
            and set(categories(s)[1]) & set(mild)
            and _same_mild_event(report.title + " " + report.text, s, report.company)
        ]
    clarification = (
        str(official.meta.get("category", ""))
        .casefold()
        .startswith(("news verification", "rumour verification", "clarification"))
    )
    denied = bool(statements) and (
        clarification or DENIAL.search(official.title) or any(DENIAL.search(s) for s in statements)
    )
    return bool(denied), any(not _HYPOTHETICAL.search(s) for s in statements) and not denied


def _publisher(doc: Document) -> str:
    """Return a normalized publisher key, using original source for Google News."""
    source = normalize(doc.source)
    publisher = doc.meta.get("publisher")
    if not publisher and source == "google news":
        publisher = doc.meta.get("original_source")
    name = normalize(publisher or source).removeprefix("the ")
    return "".join(re.findall(r"[^\W_]+", name))


def corroborated(
    d: Document,
    sev: list[str],
    mild: list[str],
    tier1: dict[str | None, list[Document]],
    news: list[Document],
    origin: dict[str, str],
) -> tuple[bool, str]:
    """Decide whether a material report is backed by an official document or by independent news."""
    confirming = None
    for t in tier1.get(d.company, []):
        denied, affirmed = official_event(d, t, sev, mild)
        if denied:
            return False, f"contradicted: official clarification {t.doc_id} answers this report"
        if affirmed and confirming is None:
            confirming = t.doc_id
    if sev and d.meta.get("added_live"):
        if confirming is not None:
            from .live import is_rate_item, verify_official

            # An earlier submission can now match a filing that arrived after it.
            match = None if is_rate_item(d) else verify_official(d, tier1[d.company])
            if match is not None and not match.historical:
                return True, f"corroborated by official document {match.doc.doc_id}"
        return False, f"unverified {'/'.join(sev)} allegation: no official filing states it"
    if confirming is not None:
        return True, f"corroborated by official document {confirming}"
    if sev:
        return False, f"unverified {'/'.join(sev)} allegation: no official filing reports this event"
    if d.kind == Kind.NEWS:
        publishers: set[str] = set()
        indep: set[str] = set()
        for o in [d, *news] if not d.meta.get("added_live") else news:
            text = o.title + " " + o.text
            publisher = _publisher(o)
            if (
                o.company == d.company
                and abs((o.date - d.date).days) <= EVENT_WINDOW_DAYS
                and _same_mild_event(d.title + " " + d.text, text, d.company)
                and publisher
                and publisher not in publishers
                and origin[o.doc_id] not in indep
            ):
                publishers.add(publisher)
                indep.add(origin[o.doc_id])
        if len(indep) >= MIN_INDEPENDENT_ORIGINS:
            return True, f"reported by {len(indep)} independent news origins"
        return False, f"unverified {'/'.join(mild)} report: {len(indep)} independent news origins, no official filing"
    if d.kind == Kind.SOCIAL:
        return False, f"unverified {'/'.join(mild)} claim from social media"
    return False, f"unverified {'/'.join(mild)} claim: no official filing or independent reports confirm it"
