"""Privacy-preserving de-identification of parsed email records.

Two responsibilities:

1. Produce a *sanitized* copy of each record where direct identifiers (emails,
   personal names, company domains, IPs, phone numbers, tracking/amount tokens)
   are replaced by neutral placeholders. Sanitized text is what conditions the
   generator, so the LLM/template engine never sees raw PII.

2. Build an :class:`IdentifierIndex` of every original identifier observed. The
   privacy gate (``src/privacy.py``) uses this to guarantee no real identifier
   leaks into a synthetic email.

Regex-based by default; optional spaCy NER catches free-text person/org names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from .eml_parser import EmailRecord

# --------------------------------------------------------------------------- regex
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)
DOMAIN_RE = re.compile(r"\b(?:[a-zA-Z0-9\-]+\.)+[a-zA-Z]{2,}\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IPV6_RE = re.compile(r"\b(?:[0-9a-fA-F]{0,4}:){2,}[0-9a-fA-F]{0,4}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,4}\)?[\s.\-]?){2,4}\d{2,4}(?!\d)")
MONEY_RE = re.compile(r"[$£€]\s?\d[\d,]*(?:\.\d{2})?\b")
TRACKING_RE = re.compile(r"\b(?:[A-Z]{2,}\d{6,}|\d{10,})\b")
MSGID_RE = re.compile(r"<[^<>@\s]+@[^<>@\s]+>")

# A stop-list so we don't treat common / marketing words as personal names. The
# capitalized-bigram heuristic below would otherwise extract phrases like
# "You Won" or "Flash Sale" as names and then falsely flag synthetic emails that
# reuse those everyday words as identifier leaks.
_NAME_STOP = {
    "Subject", "From", "To", "Date", "Received", "Return", "Path", "Reply", "Sender",
    "You", "Your", "Yours", "We", "Our", "Us", "They", "Their", "This", "That",
    "These", "Those", "It", "He", "She", "His", "Her", "The", "And", "For", "With",
    "All", "Out", "Now", "Here", "There", "Not", "Hello", "Hi", "Dear",
    "Won", "Win", "Get", "Got", "Buy", "Shop", "Save", "Claim", "Click", "Order",
    "Read", "See", "Join", "Start", "Try", "Act", "Free", "New", "Today", "Trending",
    "Limited", "Last", "Final", "Flash", "Sale", "Deal", "Deals", "Offer", "Offers",
    "Hot", "Exclusive", "Special", "Big", "Huge", "Off", "Selling", "Favorite",
    "Recording", "Removed", "Soon", "Top", "Best", "Congratulations", "Important",
    "Update", "Account", "Verify", "Confirm", "Password", "Invoice", "Payment",
    "Document", "Review", "Action", "Required", "Please", "Thanks", "Thank",
}


@dataclass
class IdentifierIndex:
    """Every original identifier we must keep out of synthetic output."""

    emails: set[str] = field(default_factory=set)
    domains: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    ips: set[str] = field(default_factory=set)
    urls: set[str] = field(default_factory=set)

    def update(self, other: "IdentifierIndex") -> None:
        self.emails |= other.emails
        self.domains |= other.domains
        self.names |= other.names
        self.ips |= other.ips
        self.urls |= other.urls

    def all_tokens(self) -> set[str]:
        """Lower-cased union of every identifier, for fast leak checks."""
        toks = set()
        for bucket in (self.emails, self.domains, self.names, self.ips, self.urls):
            toks |= {t.lower() for t in bucket if t}
        return toks


@dataclass
class SanitizedRecord:
    """A de-identified view of an :class:`EmailRecord`."""

    source_file: str
    label: str
    subject: str
    body_text: str
    n_links: int
    identifiers: IdentifierIndex


# --------------------------------------------------------------- optional spaCy NER
_SPACY = None


def _load_spacy():  # pragma: no cover - optional dependency
    global _SPACY
    if _SPACY is not None:
        return _SPACY
    try:
        import spacy

        _SPACY = spacy.load("en_core_web_sm")
    except Exception:
        _SPACY = False
    return _SPACY


def _ner_names(text: str, use_spacy: bool) -> set[str]:
    if not use_spacy:
        return set()
    nlp = _load_spacy()
    if not nlp:  # pragma: no cover
        return set()
    doc = nlp(text[:100_000])
    return {ent.text.strip() for ent in doc.ents if ent.label_ in {"PERSON", "ORG"}}


def _heuristic_names(text: str) -> set[str]:
    """Catch 'Firstname Lastname' style capitalized bigrams without NER."""
    names: set[str] = set()
    for m in re.finditer(r"\b([A-Z][a-z]{1,15})\s+([A-Z][a-z]{1,15})\b", text):
        a, b = m.group(1), m.group(2)
        if a in _NAME_STOP or b in _NAME_STOP:
            continue
        names.add(m.group(0))
    return names


def collect_identifiers(rec: EmailRecord, use_spacy: bool = False) -> IdentifierIndex:
    """Extract every direct identifier from a raw record."""
    blob = "\n".join(
        [rec.subject, rec.from_name, rec.from_addr, " ".join(rec.to_addrs), rec.body_text, rec.raw_headers]
    )
    idx = IdentifierIndex()
    idx.emails |= set(EMAIL_RE.findall(blob))
    idx.urls |= set(URL_RE.findall(blob)) | set(rec.links)
    idx.ips |= set(IPV4_RE.findall(blob)) | set(IPV6_RE.findall(blob))
    # domains: from emails + bare domains in the visible text/headers
    idx.domains |= {e.split("@", 1)[1] for e in idx.emails if "@" in e}
    idx.domains |= {d for d in DOMAIN_RE.findall(rec.body_text)}
    # names: from the From display name + NER/heuristics over the body
    if rec.from_name and not EMAIL_RE.match(rec.from_name):
        idx.names.add(rec.from_name)
    idx.names |= _ner_names(rec.body_text, use_spacy)
    idx.names |= _heuristic_names(rec.body_text)
    return idx


def sanitize_text(text: str, redact: str, idx: IdentifierIndex) -> str:
    """Replace identifiers in *text* with neutral placeholders."""
    if not text:
        return text
    out = text
    out = EMAIL_RE.sub(redact + "_EMAIL", out)
    out = URL_RE.sub(redact + "_URL", out)
    out = IPV4_RE.sub(redact + "_IP", out)
    out = IPV6_RE.sub(redact + "_IP", out)
    out = MSGID_RE.sub(redact + "_MSGID", out)
    out = MONEY_RE.sub(redact + "_AMOUNT", out)
    out = TRACKING_RE.sub(redact + "_REF", out)
    # Replace known names last (longest first to avoid partial overlaps).
    for name in sorted(idx.names, key=len, reverse=True):
        if name.strip():
            out = re.sub(re.escape(name), redact + "_NAME", out)
    out = PHONE_RE.sub(redact + "_PHONE", out)
    return out


def sanitize_record(rec: EmailRecord, redact: str, use_spacy: bool) -> SanitizedRecord:
    idx = collect_identifiers(rec, use_spacy=use_spacy)
    return SanitizedRecord(
        source_file=rec.source_file,
        label=rec.label,
        subject=sanitize_text(rec.subject, redact, idx),
        body_text=sanitize_text(rec.body_text, redact, idx),
        n_links=len(rec.links),
        identifiers=idx,
    )


def sanitize_all(
    records: Iterable[EmailRecord], redact: str, use_spacy: bool = False
) -> tuple[list[SanitizedRecord], IdentifierIndex]:
    """Sanitize every record and return (sanitized, global identifier index)."""
    sanitized: list[SanitizedRecord] = []
    global_idx = IdentifierIndex()
    for rec in records:
        s = sanitize_record(rec, redact, use_spacy)
        sanitized.append(s)
        global_idx.update(s.identifiers)
    return sanitized, global_idx
