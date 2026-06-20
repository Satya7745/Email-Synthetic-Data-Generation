"""Optional LLM enrichment engine.

Used only when ``generate.engine`` is ``llm`` or ``hybrid``. It performs *few-shot*
prompting (never fine-tuning) using the already de-identified sample skeletons as
structural hints. Safety properties:

* Personal/brand identifiers are never sent — only sanitized text is.
* The model is told to emit ``{{URL}}``/``{{SENDER}}`` placeholders, which we
  replace with reserved-TLD values from :class:`SeedBank`, so the model cannot
  introduce a real domain.
* Output is required as strict JSON and validated before use.

If the ``openai`` package or an API key is missing, :pyattr:`available` is False
and the orchestrator falls back to the template engine.
"""
from __future__ import annotations

import json
import os
import random
import re
from typing import Any

from ..schema import GeneratedEmail
from ..seeds import SeedBank, ALL_BRANDS

_SYSTEM_PROMPT = """You generate SYNTHETIC training emails for a defensive email-security \
classifier. You are given a class label and de-identified structural hints. Produce ONE \
new, original email of the requested class.

Rules:
- Do NOT copy phrases from the hints; invent fresh wording.
- Do NOT use any real person names, company names, domains, or URLs.
- Where a link or sender address is needed, output the literal placeholders {{URL}} and \
{{SENDER}} — they will be replaced downstream.
- Keep it realistic for the class (phish = deceptive/urgent, spam = promotional, \
legit = ordinary business correspondence).
- Respond with STRICT JSON only: {"subject": str, "body": str, "intent": str}."""

_INTENT_HINTS = {
    "phish": "credential theft, invoice fraud, shared-document lure, account suspension",
    "spam": "promotional offer, prize/sweepstakes, weight-loss, flash sale",
    "legit": "meeting invite, order receipt, HR/IT notice, newsletter",
}

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMGenerator:
    """Thin multi-provider client that yields :class:`GeneratedEmail` objects."""

    def __init__(self, llm_cfg: dict[str, Any], seed_bank: SeedBank, rng: random.Random) -> None:
        self.cfg = llm_cfg
        self.seed_bank = seed_bank
        self.rng = rng
        self.provider = llm_cfg.get("provider", "openai")
        self.model = llm_cfg.get("model", "gpt-4o-mini")
        self._client = None
        self._init_error: str | None = None
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        try:
            if self.provider in {"openai", "azure"}:
                from openai import AzureOpenAI, OpenAI  # type: ignore

                if self.provider == "azure":
                    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
                    key = os.environ.get("AZURE_OPENAI_API_KEY")
                    if not (endpoint and key):
                        self._init_error = "AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY not set"
                        return
                    self._client = AzureOpenAI(
                        azure_endpoint=endpoint,
                        api_key=key,
                        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-06-01"),
                    )
                else:
                    key = os.environ.get("OPENAI_API_KEY")
                    if not key:
                        self._init_error = "OPENAI_API_KEY not set"
                        return
                    self._client = OpenAI(api_key=key)
            elif self.provider == "ollama":
                # Ollama exposes an OpenAI-compatible endpoint locally.
                from openai import OpenAI  # type: ignore

                self._client = OpenAI(
                    base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                    api_key="ollama",
                )
            else:
                self._init_error = f"unknown provider: {self.provider}"
        except ImportError:
            self._init_error = "the 'openai' package is not installed (pip install openai)"
        except Exception as exc:  # pragma: no cover - defensive
            self._init_error = str(exc)

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def init_error(self) -> str | None:
        return self._init_error

    # ------------------------------------------------------------- generation
    def _build_user_prompt(self, label: str, examples: list[str]) -> str:
        hint_block = "\n---\n".join(e[:600] for e in examples[:3]) if examples else "(no examples)"
        return (
            f"Class label: {label}\n"
            f"Typical motivations: {_INTENT_HINTS.get(label, '')}\n\n"
            f"De-identified structural hints (do NOT copy wording):\n{hint_block}\n\n"
            f"Generate one new {label} email now as strict JSON."
        )

    def _postprocess(self, raw: str, label: str) -> GeneratedEmail | None:
        match = _JSON_RE.search(raw)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        subject = str(data.get("subject", "")).strip()
        body = str(data.get("body", "")).strip()
        intent = str(data.get("intent", "llm")).strip() or "llm"
        if not subject or not body:
            return None

        brand = self.seed_bank.brand(ALL_BRANDS)
        suspicious = label == "phish"
        url = self.seed_bank.url(brand, suspicious=suspicious, intent="verify")
        sender_addr = self.seed_bank.email_addr(brand, suspicious=suspicious)

        # Replace placeholders; if the model forgot them, append a link for non-legit.
        subject = subject.replace("{{URL}}", url).replace("{{SENDER}}", sender_addr)
        body = body.replace("{{URL}}", url).replace("{{SENDER}}", sender_addr)
        links = re.findall(r"https?://\S+", body)
        if not links and label != "legit":
            body += f"\n\n{url}"
            links = [url]

        return GeneratedEmail(
            label=label,
            intent=f"llm:{intent}",
            subject=subject,
            body=body,
            sender_name=brand,
            sender_addr=sender_addr,
            recipient=self.seed_bank.recipient(),
            links=links,
            attachments=[],
            brand=brand,
            entity_type="fictional",
            length_band="medium",
            generator="llm",
        )

    def generate(self, label: str, examples: list[str]) -> GeneratedEmail | None:
        if not self.available:
            return None
        try:
            resp = self._client.chat.completions.create(  # type: ignore[union-attr]
                model=self.model,
                temperature=float(self.cfg.get("temperature", 0.9)),
                max_tokens=int(self.cfg.get("max_tokens", 600)),
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": self._build_user_prompt(label, examples)},
                ],
            )
            raw = resp.choices[0].message.content or ""
        except Exception as exc:  # pragma: no cover - network/runtime
            print(f"[llm] generation call failed: {exc}")
            return None
        return self._postprocess(raw, label)
