"""Structural feature extraction and per-class profiling.

We deliberately condition generation on *structure* (link counts, length bands,
urgency density, greeting style, capitalization) rather than raw text. These
aggregate statistics are what the architecture calls "templates": they capture
the shape of each class without memorizing wording, and they double as the
ground truth for the statistical-validation stage.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Iterable

from .sanitize import SanitizedRecord

URGENCY_WORDS = {
    "urgent", "immediately", "now", "action", "required", "verify", "suspend",
    "suspended", "expire", "expires", "final", "warning", "alert", "confirm",
    "limited", "last", "today", "deadline", "important", "asap", "fail",
}
MONEY_WORDS = {"invoice", "payment", "deposit", "refund", "wire", "transfer", "$", "usd"}
PRIZE_WORDS = {"win", "won", "winner", "prize", "free", "gift", "congratulations", "reward"}

WORD_RE = re.compile(r"[A-Za-z']+")
SENT_RE = re.compile(r"[.!?]+")


@dataclass
class EmailFeatures:
    label: str
    n_links: int
    n_words: int
    n_sentences: int
    subject_len: int
    urgency_score: float
    money_score: float
    prize_score: float
    caps_ratio: float
    exclamation_count: int
    has_greeting: bool


@dataclass
class ClassProfile:
    """Aggregate statistics for one class, used to steer + validate generation."""

    label: str
    n_samples: int
    links_mean: float = 0.0
    links_std: float = 0.0
    words_mean: float = 0.0
    words_std: float = 0.0
    urgency_mean: float = 0.0
    money_mean: float = 0.0
    prize_mean: float = 0.0
    caps_mean: float = 0.0
    samples: list[EmailFeatures] = field(default_factory=list)

    def length_band(self) -> tuple[int, int]:
        lo = max(20, int(self.words_mean - self.words_std))
        hi = max(lo + 30, int(self.words_mean + self.words_std))
        return lo, hi


def _ratio(words: list[str], vocab: set[str]) -> float:
    if not words:
        return 0.0
    hits = sum(1 for w in words if w.lower() in vocab)
    return hits / len(words)


def extract_features(rec: SanitizedRecord) -> EmailFeatures:
    return features_from_text(rec.label, rec.subject, rec.body_text, rec.n_links)


def features_from_text(label: str, subject: str, body: str, n_links: int) -> EmailFeatures:
    """Compute structural features from raw fields (works for real or synthetic)."""
    text = body or ""
    words = WORD_RE.findall(text)
    sentences = [s for s in SENT_RE.split(text) if s.strip()]
    letters = [c for c in text if c.isalpha()]
    caps = [c for c in letters if c.isupper()]
    money_hits = _ratio(words, MONEY_WORDS) + (1.0 if "$" in text else 0.0)
    return EmailFeatures(
        label=label,
        n_links=n_links,
        n_words=len(words),
        n_sentences=len(sentences),
        subject_len=len(WORD_RE.findall(subject or "")),
        urgency_score=_ratio(words, URGENCY_WORDS),
        money_score=min(money_hits, 1.0),
        prize_score=_ratio(words, PRIZE_WORDS),
        caps_ratio=(len(caps) / len(letters)) if letters else 0.0,
        exclamation_count=text.count("!"),
        has_greeting=bool(re.match(r"\s*(dear|hello|hi|greetings)", text, re.IGNORECASE)),
    )


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.pstdev(values))


def build_profiles(records: Iterable[SanitizedRecord]) -> dict[str, ClassProfile]:
    """Group records by label and compute a :class:`ClassProfile` for each."""
    by_label: dict[str, list[EmailFeatures]] = {}
    for rec in records:
        by_label.setdefault(rec.label, []).append(extract_features(rec))

    profiles: dict[str, ClassProfile] = {}
    for label, feats in by_label.items():
        links_mean, links_std = _mean_std([f.n_links for f in feats])
        words_mean, words_std = _mean_std([f.n_words for f in feats])
        profiles[label] = ClassProfile(
            label=label,
            n_samples=len(feats),
            links_mean=links_mean,
            links_std=links_std,
            words_mean=words_mean,
            words_std=words_std,
            urgency_mean=_mean_std([f.urgency_score for f in feats])[0],
            money_mean=_mean_std([f.money_score for f in feats])[0],
            prize_mean=_mean_std([f.prize_score for f in feats])[0],
            caps_mean=_mean_std([f.caps_ratio for f in feats])[0],
            samples=feats,
        )
    return profiles
