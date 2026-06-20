"""Lightweight content classifier used as a self-consistency gate.

The architecture calls for verifying that each generated email is actually
recognizable as its intended class. We train a fast TF-IDF + logistic-regression
model (word + char n-grams) on a labeled pool, then require every candidate to be
predicted as its target label with sufficient confidence. Candidates that don't
"read" like their class are rejected.

This is intentionally a small, transparent model — not the detector you would
ship — its only job is quality control on the synthetic set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .schema import GeneratedEmail


def _build_pipeline() -> Pipeline:
    word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english"
    )
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    return Pipeline(
        [
            ("features", FeatureUnion([("word", word), ("char", char)])),
            ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")),
        ]
    )


@dataclass
class ClassifierReport:
    cv_accuracy: float
    n_train: int
    classes: list[str]


class ClassifierGate:
    """Trains on labeled text and validates candidate labels."""

    def __init__(self, min_confidence: float = 0.55) -> None:
        self.min_confidence = min_confidence
        self.pipeline = _build_pipeline()
        self.classes_: list[str] = []
        self._fitted = False

    @staticmethod
    def _text(subject: str, body: str) -> str:
        return f"{subject}\n{body}"

    def fit(self, texts: list[str], labels: list[str]) -> ClassifierReport:
        self.pipeline.fit(texts, labels)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        self._fitted = True

        # Cross-validate with a fold count that every class can support.
        cv = min(5, _min_class_count(labels))
        cv_acc = float("nan")
        if cv >= 2:
            try:
                scores = cross_val_score(_build_pipeline(), texts, labels, cv=cv)
                cv_acc = float(scores.mean())
            except ValueError:
                cv_acc = float("nan")
        return ClassifierReport(cv_accuracy=cv_acc, n_train=len(texts), classes=self.classes_)

    def predict(self, email: GeneratedEmail) -> tuple[str, float]:
        if not self._fitted:
            raise RuntimeError("ClassifierGate.predict called before fit")
        text = self._text(email.subject, email.body)
        proba = self.pipeline.predict_proba([text])[0]
        idx = int(np.argmax(proba))
        return self.classes_[idx], float(proba[idx])

    def check(self, email: GeneratedEmail) -> tuple[bool, str, float]:
        label, conf = self.predict(email)
        ok = (label == email.label) and (conf >= self.min_confidence)
        return ok, label, conf


def _min_class_count(labels: list[str]) -> int:
    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    return min(counts.values()) if counts else 0
