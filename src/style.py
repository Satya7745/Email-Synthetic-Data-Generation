"""Optional 'strong language' styling for lexical variety.

Real inboxes contain mild profanity across *every* category — an annoyed
colleague, a ranty newsletter, aggressive spam. If profanity only ever appeared
in spam, a classifier would learn a brittle "profanity => spam" shortcut and look
artificially good. This injector sprinkles a curated, MILD set of strong-language
terms into a configurable fraction of all classes (legit included) so the dataset
has that variety and the signal is not class-defining.

The wordlist lives in ``config.yaml`` (``style.profanity.words``) and is kept
intentionally mild; extend it there if your use case needs stronger terms.
Because spicing happens *before* the privacy/classifier/heuristic gates, every
filter still sees the final text.
"""
from __future__ import annotations

import random
import re

from .schema import GeneratedEmail

# Adjective / keyword anchors where an intensifier reads naturally.
_ANCHORS = [
    "great", "good", "amazing", "incredible", "huge", "best", "exclusive",
    "urgent", "important", "limited", "free", "new", "easy", "massive", "big",
    "special", "perfect", "simple", "serious", "real",
]
# Skip lines that are links, addresses, slots, greetings or signatures.
_SKIP_TOKENS = ("http", "@", "{")


class ProfanityInjector:
    """Sprinkles mild strong-language into emails for lexical variety."""

    def __init__(self, style_cfg: dict | None, rng: random.Random) -> None:
        prof = (style_cfg or {}).get("profanity", {}) or {}
        self.enabled = bool(prof.get("enabled", False))
        self.rate = prof.get("rate", {}) or {}
        self.max_per_email = int(prof.get("max_per_email", 2))
        self.subject_rate = float(prof.get("spice_subject_rate", 0.0))
        self.words = list(prof.get("words", [])) or ["damn", "freaking", "crap"]
        self.rng = rng

    def _word(self) -> str:
        return self.rng.choice(self.words)

    def _spice_line(self, line: str) -> str | None:
        """Insert one mild term into *line*; return the new line or None."""
        stripped = line.strip()
        low = stripped.lower()
        # Only spice real sentences: skip links, addresses, slots, greetings,
        # sign-offs, and short signature / footer lines (names, titles).
        if len(stripped.split()) < 5 or any(tok in low for tok in _SKIP_TOKENS):
            return None
        if stripped.endswith(",") or stripped.endswith(":"):
            return None
        word = self._word()

        # Strategy 1: intensify a known adjective ("great" -> "damn great"),
        # fixing a/an agreement for the inserted word.
        for anchor in self.rng.sample(_ANCHORS, len(_ANCHORS)):
            m = re.search(rf"\b{anchor}\b", line, re.IGNORECASE)
            if m:
                head, tail = line[: m.start()], line[m.start():]
                vowel = word[0].lower() in "aeiou"
                if not vowel and re.search(r"\ban\s$", head, re.IGNORECASE):
                    head = re.sub(r"\ban(\s)$", r"a\1", head, flags=re.IGNORECASE)
                elif vowel and re.search(r"\ba\s$", head, re.IGNORECASE):
                    head = re.sub(r"\ba(\s)$", r"an\1", head, flags=re.IGNORECASE)
                return f"{head}{word} {tail}"

        # Strategy 2: replace a generic intensifier ("very" -> "damn").
        if re.search(r"\b(very|really)\b", line, re.IGNORECASE):
            return re.sub(r"\b(very|really)\b", word, line, count=1, flags=re.IGNORECASE)

        # Strategy 3: lead with an interjection ("Damn - ...").
        indent = line[: len(line) - len(line.lstrip())]
        body = line.lstrip()
        return f"{indent}{word.capitalize()} \u2014 {body[0].lower()}{body[1:]}"

    def maybe_spice(self, email: GeneratedEmail) -> None:
        """With per-class probability, mutate *email* in place."""
        if not self.enabled:
            return
        if self.rng.random() >= float(self.rate.get(email.label, 0.0)):
            return

        target = self.rng.randint(1, max(1, self.max_per_email))
        lines = email.body.split("\n")
        idxs = [i for i, ln in enumerate(lines) if ln.strip()]
        self.rng.shuffle(idxs)
        applied = 0
        for i in idxs:
            if applied >= target:
                break
            new_line = self._spice_line(lines[i])
            if new_line and new_line != lines[i]:
                lines[i] = new_line
                applied += 1
        email.body = "\n".join(lines)

        # Optionally spice the subject for spam / phish.
        if email.label in {"spam", "phish"} and self.rng.random() < self.subject_rate:
            email.subject = f"{self._word().capitalize()} \u2014 {email.subject}"
