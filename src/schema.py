"""Shared data structures for generated emails."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class GeneratedEmail:
    """A single synthetic email and its provenance metadata."""

    label: str                       # phish | spam | legit
    intent: str                      # motivation, e.g. "invoice_fraud"
    subject: str
    body: str
    sender_name: str
    sender_addr: str
    recipient: str
    links: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    brand: str = ""                  # fictional brand the email centers on
    entity_type: str = "fictional"   # well-known vs fictional (always fictional here)
    adversarial: bool = False        # true = surface style intentionally mismatches the label
    disguise: str = ""               # "looks_legit" | "looks_spam" | "looks_phish"
    length_band: str = "medium"      # short | medium | long
    generator: str = "template"      # template | llm
    # Scores filled in by the filtering stages (for transparency / auditing).
    privacy_max_sim: float = 0.0
    clf_label: str = ""
    clf_confidence: float = 0.0
    heuristic_score: float = 0.0

    def fingerprint(self) -> str:
        """Lower-cased subject+body, used for near-duplicate detection."""
        return f"{self.subject}\n{self.body}".lower()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
