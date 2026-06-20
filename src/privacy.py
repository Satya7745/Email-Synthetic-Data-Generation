"""Privacy / leakage gate.

Rejects synthetic emails that reuse the *wording* of any original sample, while
deliberately allowing topical resemblance — we WANT synthetic spam that looks
like real spam. The earlier TF-IDF-cosine approach, fit on a handful of held-out
documents, collapsed to a degenerate vocabulary and rejected anything that merely
shared generic marketing words ("limited", "today"). That is topic overlap, not
leakage.

Leakage is now measured two ways, both robust to topic:

* word n-gram containment — the fraction of the candidate's word n-grams that
  appear verbatim in some original. Independent writing on the same topic shares
  almost no 5-grams; copying shows up immediately.
* character n-gram Jaccard — catches near-duplicate strings.

It also blocks any candidate that contains a real identifier collected during
sanitization. Comparison is against ALL originals for the strongest protection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .sanitize import IdentifierIndex
from .schema import GeneratedEmail

_WORD_RE = re.compile(r"[a-z0-9]+")
_RESERVED = {"example.com", "example.net", "example.org"}


def _word_ngrams(text: str, n: int) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _char_ngrams(text: str, n: int) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower())
    if len(t) < n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _containment(cand: set[str], ref: set[str]) -> float:
    if not cand:
        return 0.0
    return len(cand & ref) / len(cand)


@dataclass
class PrivacyReport:
    passed: bool
    max_containment: float
    max_jaccard: float
    leaked: list[str]


class PrivacyFilter:
    """Holds the reference corpus and scores candidates for verbatim leakage."""

    def __init__(
        self,
        reference_texts: list[str],
        identifiers: IdentifierIndex,
        *,
        word_ngram: int = 5,
        word_containment_max: float = 0.18,
        char_ngram: int = 8,
        char_jaccard_max: float = 0.50,
    ) -> None:
        self.word_ngram = word_ngram
        self.word_containment_max = word_containment_max
        self.char_ngram = char_ngram
        self.char_jaccard_max = char_jaccard_max
        refs = [t for t in reference_texts if t and t.strip()]
        self._ref_word = [_word_ngrams(t, word_ngram) for t in refs]
        self._ref_char = [_char_ngrams(t, char_ngram) for t in refs]
        # Multi-word names, full emails and domains for substring leak checks.
        self._id_substrings = {
            t for t in identifiers.all_tokens()
            if (" " in t) or ("@" in t) or ("." in t and len(t) > 5)
        }

    def _leaks(self, text: str) -> list[str]:
        low = text.lower()
        return [
            tok for tok in self._id_substrings
            if tok and tok not in _RESERVED and tok in low
        ]

    def check(self, email: GeneratedEmail) -> PrivacyReport:
        text = f"{email.subject}\n{email.body}"
        cand_word = _word_ngrams(text, self.word_ngram)
        cand_char = _char_ngrams(text, self.char_ngram)
        max_cont = max((_containment(cand_word, r) for r in self._ref_word), default=0.0)
        max_jac = max((_jaccard(cand_char, r) for r in self._ref_char), default=0.0)
        leaked = self._leaks(text)
        passed = (
            max_cont <= self.word_containment_max
            and max_jac <= self.char_jaccard_max
            and not leaked
        )
        return PrivacyReport(
            passed=passed, max_containment=max_cont, max_jaccard=max_jac, leaked=leaked
        )
