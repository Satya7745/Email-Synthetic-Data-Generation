"""Heuristic spam/phish scoring (a tiny, transparent SpamAssassin-style ruleset).

Returns a score in [0, 1]. The orchestrator uses it to keep each class inside an
expected band (phish/spam should look spammy; legit should not) and to down-rank
candidates that fall outside their band. It is rule-based and explainable, so the
contribution of every signal can be audited.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import GeneratedEmail

_URGENCY = re.compile(
    r"\b(urgent|immediately|now|action required|verify|suspend(ed)?|expire[sd]?|final notice|"
    r"24 hours|deadline|last chance|act now|important)\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"[$£€]\s?\d|\b(invoice|payment|deposit|wire|refund|bank|gift card)\b", re.IGNORECASE)
_PRIZE = re.compile(r"\b(win|won|winner|prize|free|congratulations|reward|selected|exclusive)\b", re.IGNORECASE)
_CRED = re.compile(r"\b(password|log ?in|sign ?in|credential|verify your|confirm your|re-?authenticate)\b", re.IGNORECASE)
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_IP_URL = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
_AT_URL = re.compile(r"https?://[^\s/]*@", re.IGNORECASE)
_ABUSED_TLD_URL = re.compile(
    r"https?://[^\s/]+\.(?:xyz|top|club|online|live|info|icu|buzz|cc|shop)\b", re.IGNORECASE
)
_MANY_SUBDOMAINS = re.compile(r"https?://(?:[^\s/.]+\.){3,}[^\s/]+", re.IGNORECASE)


@dataclass
class HeuristicReport:
    score: float
    signals: dict[str, float] = field(default_factory=dict)


def _norm(text: str) -> str:
    return text or ""


def score_email(email: GeneratedEmail) -> HeuristicReport:
    subject = _norm(email.subject)
    body = _norm(email.body)
    blob = f"{subject}\n{body}"
    letters = [c for c in blob if c.isalpha()]
    caps_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0

    signals: dict[str, float] = {}
    signals["urgency"] = 0.20 if _URGENCY.search(blob) else 0.0
    signals["money"] = 0.15 if _MONEY.search(blob) else 0.0
    signals["prize"] = 0.20 if _PRIZE.search(blob) else 0.0
    signals["credential"] = 0.20 if _CRED.search(blob) else 0.0
    signals["exclamation"] = min(0.15, 0.05 * blob.count("!"))
    signals["all_caps"] = 0.10 if caps_ratio > 0.30 else 0.0
    signals["links"] = 0.10 if _URL.search(blob) else 0.0
    signals["lookalike_domain"] = 0.20 if (_ABUSED_TLD_URL.search(blob) or _MANY_SUBDOMAINS.search(blob)) else 0.0
    signals["ip_url"] = 0.20 if _IP_URL.search(blob) else 0.0
    signals["at_obfuscation"] = 0.20 if _AT_URL.search(blob) else 0.0
    signals["insecure_link"] = 0.05 if re.search(r"http://", blob, re.IGNORECASE) else 0.0
    # Emoji / non-ascii decoration is common in spam subjects.
    signals["emoji"] = 0.10 if any(ord(ch) > 0x2190 for ch in subject) else 0.0

    score = min(1.0, sum(signals.values()))
    return HeuristicReport(score=score, signals=signals)
