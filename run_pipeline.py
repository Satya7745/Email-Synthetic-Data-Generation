"""End-to-end synthetic-email pipeline.

Stages: ingest -> de-identify -> profile -> train consistency classifier ->
controlled generation -> privacy/classifier/heuristic filtering -> balance ->
statistical validation -> serialize.

Run:
    python run_pipeline.py                 # uses config.yaml, offline template engine
    python run_pipeline.py --engine hybrid # add LLM enrichment (needs OPENAI_API_KEY)
    python run_pipeline.py --target 100    # emails per class
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from src.assemble import balance, write_dataset
from src.classifier import ClassifierGate
from src.eml_parser import load_samples
from src.features import build_profiles
from src.generators.llm_gen import LLMGenerator
from src.generators.template_gen import TemplateGenerator
from src.heuristics import score_email
from src.privacy import PrivacyFilter
from src.sanitize import sanitize_all
from src.schema import GeneratedEmail
from src.seeds import SeedBank
from src.style import ProfanityInjector
from src.validate import validate_dataset

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- config
def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def stratified_holdout(
    sanitized, fraction: float, rng: random.Random
) -> tuple[list, list]:
    """Per-class hold-out that always leaves at least one sample in 'train'."""
    by_label: dict[str, list] = {}
    for rec in sanitized:
        by_label.setdefault(rec.label, []).append(rec)
    train, holdout = [], []
    for _, items in by_label.items():
        items = items[:]
        rng.shuffle(items)
        n_hold = int(len(items) * fraction)
        n_hold = min(n_hold, max(0, len(items) - 1))  # keep >=1 for training
        holdout.extend(items[:n_hold])
        train.extend(items[n_hold:])
    return train, holdout


def build_training_pool(
    train_records, seed: int, classes: list[str], per_class: int,
    injector: ProfanityInjector,
) -> tuple[list[str], list[str]]:
    """Labeled text pool for the consistency classifier.

    Combines a separately-seeded template sample (so the model learns each class's
    style) with the real, sanitized samples (which anchor the semantics). The same
    profanity styling is applied here so the classifier treats strong language as
    class-neutral and does not reject legitimately-spiced candidates.
    """
    gen = TemplateGenerator(seed=seed + 99)
    texts: list[str] = []
    labels: list[str] = []
    for label in classes:
        for e in gen.generate_many(label, per_class):
            injector.maybe_spice(e)
            texts.append(f"{e.subject}\n{e.body}")
            labels.append(label)
    for rec in train_records:
        if rec.body_text.strip():
            texts.append(f"{rec.subject}\n{rec.body_text}")
            labels.append(rec.label)
    return texts, labels


def generate_for_class(
    label: str,
    target: int,
    cfg: dict,
    template_gen: TemplateGenerator,
    llm_gen: LLMGenerator | None,
    privacy: PrivacyFilter,
    classifier: ClassifierGate,
    injector: ProfanityInjector,
    holdout_examples: list[str],
    rng: random.Random,
) -> tuple[list[GeneratedEmail], Counter]:
    """Generate + filter to *target* survivors.

    Normal emails are spread evenly across the class's intents and must pass every
    gate. A configurable fraction are ADVERSARIAL (disguised) emails that keep
    their true label while wearing the opposite surface style; for those the
    consistency/heuristic gates are relaxed (privacy is always enforced) so they
    survive to challenge a naive detector. We record how many fool the classifier.
    """
    engine = cfg["generate"]["engine"]
    bands = cfg["heuristics"]["bands"][label]
    use_llm = llm_gen is not None and llm_gen.available and engine in {"llm", "hybrid"}

    adv_cfg = cfg.get("adversarial", {}) or {}
    adv_enabled = bool(adv_cfg.get("enabled", False))
    relax = bool(adv_cfg.get("relax_gates", True))
    adv_intents = template_gen.adversarial_intents(label) if adv_enabled else []
    adv_frac = float((adv_cfg.get("fraction", {}) or {}).get(label, 0.0)) if adv_intents else 0.0
    n_adv = round(target * adv_frac)
    n_normal = target - n_adv

    accepted: list[GeneratedEmail] = []
    seen: set[str] = set()
    reasons: Counter = Counter()
    fooled = 0

    def evaluate(cand: GeneratedEmail | None, relax_gates: bool) -> bool:
        nonlocal fooled
        if cand is None:
            return False
        if not cand.adversarial:            # keep disguises intact; spice the rest
            injector.maybe_spice(cand)
        fp = cand.fingerprint()[:200]
        if fp in seen:
            reasons["duplicate"] += 1
            return False
        prep = privacy.check(cand)          # privacy is ALWAYS enforced
        if not prep.passed:
            reasons["identifier_leak" if prep.leaked else "privacy"] += 1
            return False
        cand.privacy_max_sim = round(max(prep.max_containment, prep.max_jaccard), 3)
        cand.heuristic_score = round(score_email(cand).score, 3)
        ok, clf_label, conf = classifier.check(cand)   # verdict always recorded
        cand.clf_label = clf_label
        cand.clf_confidence = round(conf, 3)
        if relax_gates:
            if clf_label != cand.label:     # the naive detector was fooled
                fooled += 1
        else:
            lo, hi = bands
            if cand.heuristic_score < lo - 0.15 or cand.heuristic_score > hi + 0.15:
                reasons["heuristic_band"] += 1
                return False
            if not ok:
                reasons["classifier"] += 1
                return False
        seen.add(fp)
        accepted.append(cand)
        return True

    def balanced_fill(intent_list, need: int, relax_gates: bool) -> None:
        """Fill *need* survivors spread evenly across *intent_list*."""
        if need <= 0 or not intent_list:
            return
        m = len(intent_list)
        caps = {it.name: need // m + (1 if i < need % m else 0) for i, it in enumerate(intent_list)}
        got: Counter = Counter()
        added = 0
        # Pass 1: fill each intent's even quota.
        for it in intent_list:
            budget = caps[it.name] * 6 + 15
            t = 0
            while got[it.name] < caps[it.name] and t < budget and added < need:
                t += 1
                reasons["attempts"] += 1
                if evaluate(template_gen.generate(label, intent=it), relax_gates):
                    got[it.name] += 1
                    added += 1
        # Pass 2: backfill remainder from the least-represented (skip stalled).
        fails: Counter = Counter()
        stalled: set[str] = set()
        budget2 = (need - added) * 30 + 80
        t = 0
        while added < need and t < budget2:
            t += 1
            reasons["attempts"] += 1
            if use_llm and not relax_gates and rng.random() < 0.4:
                if evaluate(llm_gen.generate(label, holdout_examples) or template_gen.generate(label), relax_gates):
                    added += 1
                continue
            pool = [it for it in intent_list if it.name not in stalled] or intent_list
            it = min(pool, key=lambda x: got[x.name])
            if evaluate(template_gen.generate(label, intent=it), relax_gates):
                got[it.name] += 1
                added += 1
            else:
                fails[it.name] += 1
                if fails[it.name] > 40:
                    stalled.add(it.name)

    balanced_fill(template_gen.intents(label), n_normal, relax_gates=False)
    balanced_fill(adv_intents, n_adv, relax_gates=relax)

    reasons["attempts"] = reasons.get("attempts", 0)
    reasons["accepted"] = len(accepted)
    reasons["adversarial"] = sum(1 for e in accepted if e.adversarial)
    reasons["fooled_clf"] = fooled
    return accepted, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic email generator")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--engine", choices=["template", "llm", "hybrid"], default=None)
    parser.add_argument("--target", type=int, default=None, help="emails per class")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    if args.engine:
        cfg["generate"]["engine"] = args.engine
    if args.target:
        cfg["generate"]["target_per_class"] = args.target
    if args.seed is not None:
        cfg["seed"] = args.seed

    seed = int(cfg["seed"])
    rng = random.Random(seed)
    classes = cfg["ingest"]["classes"]
    target = int(cfg["generate"]["target_per_class"])

    samples_dir = ROOT / cfg["paths"]["samples_dir"]
    out_dir = ROOT / cfg["paths"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1. ingest
    print(f"[1/7] Ingesting samples from {samples_dir} ...")
    records = load_samples(samples_dir, cfg["ingest"]["label_map"])
    if not records:
        print("ERROR: no labeled samples found. Check ingest.label_map in config.yaml.")
        return 1
    print(f"      parsed {len(records)} emails: {dict(Counter(r.label for r in records))}")

    # ------------------------------------------------------------- 2. sanitize
    print("[2/7] De-identifying ...")
    sanitized, global_ids = sanitize_all(
        records, cfg["sanitize"]["redact_token"], cfg["sanitize"]["use_spacy_ner"]
    )
    train_records, holdout_records = stratified_holdout(
        sanitized, float(cfg["sanitize"]["holdout_fraction"]), rng
    )
    print(
        f"      identifiers indexed: {len(global_ids.emails)} emails, "
        f"{len(global_ids.domains)} domains, {len(global_ids.names)} names | "
        f"holdout={len(holdout_records)} train-visible={len(train_records)}"
    )

    # -------------------------------------------------------------- 3. profile
    print("[3/7] Profiling classes ...")
    profiles = build_profiles(train_records or sanitized)
    for label, prof in profiles.items():
        print(
            f"      {label:6s} n={prof.n_samples} words~{prof.words_mean:.0f} "
            f"links~{prof.links_mean:.1f} urgency~{prof.urgency_mean:.2f}"
        )

    # ------------------------------------------------- 4. consistency classifier
    print("[4/7] Training consistency classifier ...")
    injector = ProfanityInjector(cfg.get("style", {}), random.Random(seed + 11))
    texts, labels = build_training_pool(train_records, seed, classes, 160, injector)
    classifier = ClassifierGate(min_confidence=float(cfg["classifier"]["min_confidence"]))
    clf_report = classifier.fit(texts, labels)
    print(
        f"      trained on {clf_report.n_train} texts, "
        f"cv_accuracy={clf_report.cv_accuracy:.3f}, classes={clf_report.classes}"
    )

    # ----------------------------------------------------------- 5. generators
    print(f"[5/7] Generating (engine={cfg['generate']['engine']}) ...")
    template_gen = TemplateGenerator(seed=seed)
    llm_gen = None
    if cfg["generate"]["engine"] in {"llm", "hybrid"}:
        llm_gen = LLMGenerator(cfg["llm"], SeedBank(random.Random(seed + 7)), random.Random(seed + 7))
        if not llm_gen.available:
            print(f"      LLM unavailable ({llm_gen.init_error}); falling back to template engine.")

    holdout_examples = [r.body_text for r in holdout_records if r.body_text.strip()]
    privacy = PrivacyFilter(
        [r.body_text for r in sanitized],
        global_ids,
        word_ngram=int(cfg["privacy"]["word_ngram"]),
        word_containment_max=float(cfg["privacy"]["word_containment_max"]),
        char_ngram=int(cfg["privacy"]["char_ngram"]),
        char_jaccard_max=float(cfg["privacy"]["char_jaccard_max"]),
    )

    all_emails: list[GeneratedEmail] = []
    run_stats: dict[str, dict] = {}
    for label in classes:
        emails, reasons = generate_for_class(
            label, target, cfg, template_gen, llm_gen, privacy, classifier,
            injector, holdout_examples, rng,
        )
        all_emails.extend(emails)
        run_stats[label] = dict(reasons)
        spread = dict(Counter(e.intent for e in emails))
        adv = reasons.get("adversarial", 0)
        fooled = reasons.get("fooled_clf", 0)
        print(f"      {label:6s} accepted={len(emails)}/{target} "
              f"| {adv} hard examples ({fooled} fooled the naive classifier) "
              f"| attempts={reasons['attempts']}")
        print(f"             intents: {spread}")

    # -------------------------------------------------------------- 6. assemble
    print("[6/7] Balancing & writing dataset ...")
    final, counts = balance(all_emails, target, classes, rng)
    written = write_dataset(
        final, out_dir,
        formats=cfg["assemble"]["formats"],
        write_eml=bool(cfg["assemble"]["write_eml"]),
        watermark_header=cfg["assemble"]["watermark_header"],
    )
    print(f"      final counts: {counts}")

    # Adversarial effectiveness, measured on the FINAL balanced set.
    adv_summary: dict[str, dict] = {}
    for lbl in classes:
        items = [e for e in final if e.label == lbl]
        hard = [e for e in items if e.adversarial]
        adv_summary[lbl] = {
            "hard_examples": len(hard),
            "fooled_naive_classifier": sum(1 for e in hard if e.clf_label and e.clf_label != e.label),
        }

    # -------------------------------------------------------------- 7. validate
    print("[7/7] Validating distributions ...")
    validation = validate_dataset(final, profiles)

    report = {
        "seed": seed,
        "engine": cfg["generate"]["engine"],
        "target_per_class": target,
        "final_counts": counts,
        "adversarial_summary": adv_summary,
        "classifier_cv_accuracy": clf_report.cv_accuracy,
        "generation_stats": run_stats,
        "validation": validation,
        "outputs": written,
    }
    report_path = out_dir / "run_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nDone.")
    for kind, path in written.items():
        print(f"  {kind:5s} -> {path}")
    print(f"  report -> {report_path}")
    total_hard = sum(v["hard_examples"] for v in adv_summary.values())
    total_fooled = sum(v["fooled_naive_classifier"] for v in adv_summary.values())
    if total_hard:
        print(f"\nAdversarial: {total_hard} hard examples in the set; {total_fooled} "
              f"fooled the naive classifier (surface style hides the true label).")
    short = sum(1 for c in counts.values() if c < target)
    if short:
        print(f"\nNote: {short} class(es) under target; raise generate.oversample_factor "
              "or relax filter thresholds in config.yaml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
