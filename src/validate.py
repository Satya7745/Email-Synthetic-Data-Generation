"""Statistical validation of the synthetic set against the real samples.

Best practice is to validate synthetic data on *several* axes, not one. For each
class we compare the synthetic distribution to the original :class:`ClassProfile`
on word count, link count and urgency/money/prize density, and we measure intra-set
diversity (unique-subject ratio, near-duplicate rate). The result is a JSON-able
report consumed by ``run_pipeline`` and written to the output folder.
"""
from __future__ import annotations

import statistics
from typing import Iterable

from .features import ClassProfile, features_from_text
from .schema import GeneratedEmail


def _mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else 0.0


def _safe_ratio(a: float, b: float) -> float:
    if b == 0:
        return 0.0 if a == 0 else 1.0
    return abs(a - b) / abs(b)


def validate_class(
    label: str, emails: list[GeneratedEmail], profile: ClassProfile | None
) -> dict:
    feats = [features_from_text(e.label, e.subject, e.body, len(e.links)) for e in emails]
    words = [f.n_words for f in feats]
    links = [f.n_links for f in feats]

    syn = {
        "n": len(emails),
        "words_mean": round(_mean(words), 1),
        "links_mean": round(_mean(links), 2),
        "urgency_mean": round(_mean([f.urgency_score for f in feats]), 3),
        "money_mean": round(_mean([f.money_score for f in feats]), 3),
        "prize_mean": round(_mean([f.prize_score for f in feats]), 3),
    }

    subjects = [e.subject.strip().lower() for e in emails]
    bodies = [e.body.strip().lower() for e in emails]
    syn["unique_subject_ratio"] = round(len(set(subjects)) / len(subjects), 3) if subjects else 0.0
    syn["unique_body_ratio"] = round(len(set(bodies)) / len(bodies), 3) if bodies else 0.0
    syn["unique_intents"] = len({e.intent for e in emails})

    out: dict = {"synthetic": syn}
    if profile is not None and profile.n_samples > 0:
        ref = {
            "n": profile.n_samples,
            "words_mean": round(profile.words_mean, 1),
            "links_mean": round(profile.links_mean, 2),
            "urgency_mean": round(profile.urgency_mean, 3),
            "money_mean": round(profile.money_mean, 3),
            "prize_mean": round(profile.prize_mean, 3),
        }
        out["reference"] = ref
        out["relative_diff"] = {
            "words_mean": round(_safe_ratio(syn["words_mean"], ref["words_mean"]), 3),
            "links_mean": round(_safe_ratio(syn["links_mean"], ref["links_mean"]), 3),
            "urgency_mean": round(_safe_ratio(syn["urgency_mean"], ref["urgency_mean"]), 3),
        }
    return out


def validate_dataset(
    emails: Iterable[GeneratedEmail], profiles: dict[str, ClassProfile]
) -> dict:
    by_label: dict[str, list[GeneratedEmail]] = {}
    for e in emails:
        by_label.setdefault(e.label, []).append(e)
    report = {"per_class": {}, "total": sum(len(v) for v in by_label.values())}
    for label, items in sorted(by_label.items()):
        report["per_class"][label] = validate_class(label, items, profiles.get(label))
    return report
