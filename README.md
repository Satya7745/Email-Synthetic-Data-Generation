# Synthetic Email Generator

Privacy-preserving generation of **phishing**, **spam**, and **legitimate** emails
from a small set of real `.eml` samples. It produces a balanced, labelled corpus
(by default 100 per class) for training and evaluating defensive email classifiers
— without leaking any original content.

> **Ethical use only.** Output is intended for training/evaluating defensive
> email-security models. Every generated message is watermarked
> `X-Synthetic-Email`, uses **fictional** brands, reserved-range URLs/IPs
> (RFC 2606 / RFC 5737), and generic `example.com` recipients, so it cannot be
> repurposed to impersonate a real organization or reach a real host.

## Why not just fine-tune an LLM?

With only ~20 source emails, fine-tuning overfits and risks memorization. Instead
this uses a **controlled grammar/template engine** (offline by default) with an
optional few-shot LLM enrichment path, plus rigorous post-filtering.

## Pipeline

```
ingest (.eml)  ->  de-identify  ->  profile classes  ->  train consistency classifier
      ->  controlled generation  ->  privacy + classifier + heuristic filtering
      ->  balance  ->  statistical validation  ->  serialize (JSONL / CSV / .eml)
```

| Stage | Module |
|-------|--------|
| Parse `.eml` | [`src/eml_parser.py`](src/eml_parser.py) |
| De-identify (PII removal + identifier index) | [`src/sanitize.py`](src/sanitize.py) |
| Structural features / per-class profiles | [`src/features.py`](src/features.py) |
| Fake-but-realistic entities (brands, URLs) | [`src/seeds.py`](src/seeds.py) |
| Template / grammar engine | [`src/generators/template_gen.py`](src/generators/template_gen.py) |
| Optional LLM enrichment | [`src/generators/llm_gen.py`](src/generators/llm_gen.py) |
| Strong-language variety | [`src/style.py`](src/style.py) |
| Privacy / leakage gate | [`src/privacy.py`](src/privacy.py) |
| Self-consistency classifier gate | [`src/classifier.py`](src/classifier.py) |
| Heuristic spam scoring | [`src/heuristics.py`](src/heuristics.py) |
| Distribution validation | [`src/validate.py`](src/validate.py) |
| Dataset assembly | [`src/assemble.py`](src/assemble.py) |
| Orchestrator (CLI) | [`run_pipeline.py`](run_pipeline.py) |

## Key features

- **Privacy gate** — rejects verbatim/near-verbatim reuse (word n-gram containment +
  char n-gram Jaccard) and any leaked identifier, while *allowing* topical
  resemblance to real spam.
- **Realistic phishing URLs** — typosquatting, lookalike subdomains, abused TLDs,
  `user@host` obfuscation, and IP literals (RFC 5737 documentation ranges).
- **Lexical variety** — a configurable, mild strong-language injector applied
  across *all* classes so a detector can't learn "profanity = spam".
- **Adversarial hard examples** — emails whose surface style contradicts their true
  label (phishing that reads benign; legit that reads spammy/phishy). They keep
  their true label and are designed to fool a naive classifier. The run report
  records how many succeed.

## Setup

```powershell
pip install -r requirements.txt
```

Place your own `.eml` files in `Email Samples/` (this folder is git-ignored because
real emails contain PII). Filenames are mapped to labels via `ingest.label_map` in
[`config.yaml`](config.yaml).

## Usage

```powershell
python run_pipeline.py                  # offline template engine (default)
python run_pipeline.py --target 100     # emails per class
python run_pipeline.py --engine hybrid  # add LLM enrichment (needs OPENAI_API_KEY)
```

Everything is configurable in [`config.yaml`](config.yaml): generation engine,
adversarial fractions, profanity rates, privacy thresholds, and filter gates.

## Output (`output/`, git-ignored)

```
output/
  synthetic_emails.jsonl     # one record per email (full metadata)
  synthetic_emails.csv       # flat table
  run_report.json            # counts, adversarial summary, validation metrics
  eml/
    phish/  spam/  legit/    # individual .eml files, descriptive names
```

`.eml` filenames are self-describing, e.g.
`Fake_Invoice_LumenMart_Image_Phish_006.eml` or the adversarial
`InvoiceDue_CortexaSystems_Legit_looksLike_Phish_049.eml`.

## License

Provided as-is for defensive security research. Review your organization's policies
before using real source emails.
