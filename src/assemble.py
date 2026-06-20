"""Final dataset assembly and serialization.

Balances the filtered candidates to the target count per class and writes the
artifacts: a JSONL record file, a flat CSV, and (optionally) individual `.eml`
files. Every emitted email carries an ``X-Synthetic-Email`` header so it can never
be mistaken for a real message.
"""
from __future__ import annotations

import csv
import email.utils
import json
import random
import re
import shutil
from email.header import Header
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable

from .schema import GeneratedEmail

# Only image attachments are emitted; anything else is dropped defensively.
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".tif", ".tiff")

# Human-readable description for each generation intent, used in .eml filenames
# so the content is obvious at a glance (e.g. "Fake_Invoice_Image_Phish_003.eml").
_INTENT_LABELS = {
    "document_share": "Shared_Document",
    "invoice_fraud": "Fake_Invoice",
    "account_suspension": "Account_Suspension",
    "mfa_reset": "Password_Reset",
    "payroll_redirect": "Payroll_Update",
    "package_redelivery": "Parcel_Redelivery",
    "weight_loss": "Weight_Loss",
    "prize_winner": "Prize_Winner",
    "flash_sale": "Flash_Sale",
    "crypto_investment": "Crypto_Investment",
    "survey_reward": "Survey_Reward",
    "meeting_invite": "Meeting_Invite",
    "order_receipt": "Order_Receipt",
    "it_maintenance": "IT_Maintenance",
    "hr_policy": "HR_Policy",
    "shipping_update": "Shipping_Update",
    "newsletter": "Newsletter",
    # adversarial / disguised intents
    "phish_meeting_followup": "MeetingFollowup",
    "phish_doc_review": "DocReview",
    "phish_brand_update": "BrandUpdate",
    "phish_receipt_confirm": "ReceiptConfirm",
    "legit_password_notice": "PasswordNotice",
    "legit_payroll_confirm": "PayrollConfirm",
    "legit_flash_sale": "FlashSaleUrgent",
    "legit_invoice_due": "InvoiceDue",
    "spam_personal_rec": "PersonalRec",
    "spam_plain_update": "PlainUpdate",
}


def _intent_desc(intent: str) -> str:
    """Map an intent to a Title_Case description (handles 'llm:...' too)."""
    base = _INTENT_LABELS.get(intent)
    if base:
        return base
    tail = intent.split(":")[-1]
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", tail) if p]
    return "_".join(p.capitalize() for p in parts) or "Email"


def _media_tag(email_obj: GeneratedEmail) -> str:
    """Indicate the dominant media: image attachment, link, or plain text."""
    if any(a.lower().endswith(_IMAGE_EXTS) for a in email_obj.attachments):
        return "Image"
    if email_obj.links:
        return "Link"
    return "Text"


def _slug_brand(brand: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "", brand or "")
    return s[:18] or "Generic"


def descriptive_filename(email_obj: GeneratedEmail, index: int) -> str:
    """Self-describing filename.

    Normal:      Flash_Sale_NimbusStore_Link_Spam_012.eml
    Adversarial: MeetingFollowup_Cortexa_Phish_looksLike_Legit_003.eml
    """
    desc = _intent_desc(email_obj.intent)
    brand = _slug_brand(email_obj.brand)
    cls = email_obj.label.capitalize()
    if email_obj.adversarial and email_obj.disguise:
        looks = email_obj.disguise.replace("looks_", "").capitalize()
        return f"{desc}_{brand}_{cls}_looksLike_{looks}_{index:03d}.eml"
    return f"{desc}_{brand}_{_media_tag(email_obj)}_{cls}_{index:03d}.eml"


def balance(
    emails: list[GeneratedEmail], target_per_class: int, classes: list[str], rng: random.Random
) -> tuple[list[GeneratedEmail], dict[str, int]]:
    """Trim/sample to exactly *target_per_class* per class where possible."""
    by_label: dict[str, list[GeneratedEmail]] = {c: [] for c in classes}
    for e in emails:
        by_label.setdefault(e.label, []).append(e)

    final: list[GeneratedEmail] = []
    counts: dict[str, int] = {}
    for label in classes:
        pool = by_label.get(label, [])
        rng.shuffle(pool)
        chosen = pool[:target_per_class]
        counts[label] = len(chosen)
        final.extend(chosen)
    rng.shuffle(final)
    return final, counts


def _safe_addr(name: str, addr: str) -> str:
    """RFC-2047 encode a display name if it has non-ASCII; keep the addr ASCII."""
    addr = addr.encode("ascii", "ignore").decode("ascii") or "no-reply@synthetic.example"
    try:
        return email.utils.formataddr((name, addr))
    except UnicodeEncodeError:
        return email.utils.formataddr((str(Header(name, "utf-8")), addr))


def to_eml(email_obj: GeneratedEmail, watermark_header: str, index: int) -> str:
    """Render a :class:`GeneratedEmail` to RFC-822 text with a synthetic marker."""
    msg = EmailMessage()
    msg[watermark_header] = "true; generator=synthetic-email-generator"
    msg["X-Synthetic-Class"] = email_obj.label
    msg["X-Synthetic-Intent"] = email_obj.intent
    msg["From"] = _safe_addr(email_obj.sender_name, email_obj.sender_addr)
    msg["To"] = email_obj.recipient
    msg["Subject"] = email_obj.subject
    msg["Date"] = email.utils.formatdate(localtime=True)
    msg["Message-ID"] = email.utils.make_msgid(domain="synthetic.example")
    body = email_obj.body
    images = [a for a in email_obj.attachments if a.lower().endswith(_IMAGE_EXTS)]
    if images:
        body += "\n\n[Attachments: " + ", ".join(images) + "]"
    msg.set_content(body)
    return msg.as_string()


def write_jsonl(emails: Iterable[GeneratedEmail], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for i, e in enumerate(emails):
            row = e.to_dict()
            row["id"] = f"syn-{i:04d}"
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(emails: list[GeneratedEmail], path: Path) -> None:
    fields = [
        "id", "label", "intent", "brand", "adversarial", "disguise",
        "subject", "body", "sender_name", "sender_addr",
        "recipient", "links", "attachments", "entity_type", "length_band",
        "generator", "privacy_max_sim", "clf_label", "clf_confidence", "heuristic_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for i, e in enumerate(emails):
            row = e.to_dict()
            row["id"] = f"syn-{i:04d}"
            row["links"] = " | ".join(e.links)
            row["attachments"] = " | ".join(e.attachments)
            writer.writerow(row)


def write_eml_files(emails: list[GeneratedEmail], out_dir: Path, watermark_header: str) -> None:
    eml_root = out_dir / "eml"
    # Start clean so old flat / stale files don't linger across runs.
    if eml_root.exists():
        shutil.rmtree(eml_root)
    per_class: dict[str, int] = {}
    for i, e in enumerate(emails):
        cls_dir = eml_root / e.label          # output/eml/<phish|spam|legit>/
        cls_dir.mkdir(parents=True, exist_ok=True)
        n = per_class.get(e.label, 0) + 1
        per_class[e.label] = n
        text = to_eml(e, watermark_header, i)
        (cls_dir / descriptive_filename(e, n)).write_text(text, encoding="utf-8")


def write_dataset(
    emails: list[GeneratedEmail],
    out_dir: str | Path,
    *,
    formats: list[str],
    write_eml: bool,
    watermark_header: str,
) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    if "jsonl" in formats:
        p = out_dir / "synthetic_emails.jsonl"
        write_jsonl(emails, p)
        written["jsonl"] = str(p)
    if "csv" in formats:
        p = out_dir / "synthetic_emails.csv"
        write_csv(emails, p)
        written["csv"] = str(p)
    if write_eml or "eml" in formats:
        write_eml_files(emails, out_dir, watermark_header)
        written["eml"] = str(out_dir / "eml")

    return written
