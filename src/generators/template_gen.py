"""Offline template / grammar generation engine.

This is the default workhorse. With only ~20 source emails, fine-tuning an LLM
would overfit and risk memorization, so we instead drive a controlled grammar:
each *intent* (attacker / sender motivation) carries a pool of subject lines,
openers, body paragraphs and calls-to-action with typed slots. Slots are filled
from :mod:`src.seeds` (fictional brands, names, reserved-TLD URLs), giving a
large combinatorial space of realistic-but-novel messages.

Intents mirror the categories seen in the real samples (document-share, invoice
fraud, prize/weight-loss spam, HR/IT notices, ...) so the structural statistics
of the synthetic set line up with the originals.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ..schema import GeneratedEmail
from ..seeds import (
    GREETINGS,
    SIGN_OFFS,
    SeedBank,
    FICTIONAL_BANKS,
    FICTIONAL_RETAIL,
    FICTIONAL_SHIPPING,
    FICTIONAL_TECH,
    FICTIONAL_STREAMING,
    FICTIONAL_HR,
    ALL_BRANDS,
)

_BAND_PARAS = {"short": 1, "medium": 2, "long": 3}
_SLOT_RE = re.compile(r"\{(\w+)\}")

# Policy: emails may carry IMAGE attachments only (everything else is dropped).
# Links/URLs are part of the body, not attachments, and are always allowed.
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".tif", ".tiff")


def _is_image(filename: str) -> bool:
    return filename.lower().endswith(IMAGE_EXTS)


@dataclass
class Intent:
    name: str
    label: str
    pool: list[str]
    subjects: list[str]
    openers: list[str]
    bodies: list[str]
    ctas: list[str]
    url_intent: str = "verify"
    suspicious_link: bool = False
    person_sender: bool = False
    role: str = "no-reply"
    footers: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    n_links: tuple[int, int] = (1, 1)
    adversarial: bool = False     # surface style intentionally mismatches the label
    disguise: str = ""            # "looks_legit" | "looks_spam" | "looks_phish"


def _fill(template: str, ctx: dict, seed: SeedBank, intent: Intent) -> str:
    """Replace {slots} in *template* from *ctx*, generating lazily as needed."""

    def repl(m: re.Match) -> str:
        key = m.group(1)
        if key not in ctx:
            if key == "url":
                ctx[key] = seed.url(ctx["brand"], suspicious=intent.suspicious_link, intent=intent.url_intent)
            elif key == "amount":
                ctx[key] = seed.amount()
            elif key == "ref":
                ctx[key] = seed.ref_number()
            elif key == "order":
                ctx[key] = seed.order_id()
            elif key == "date":
                ctx[key] = seed.future_date()
            else:
                ctx[key] = ""
        return str(ctx[key])

    return _SLOT_RE.sub(repl, template)


def render(intent: Intent, seed: SeedBank, rng: random.Random, band: str) -> GeneratedEmail:
    brand = seed.brand(intent.pool)
    recipient_person = seed.person()
    recipient_first = recipient_person.split()[0]
    sender_person = seed.person()

    ctx: dict = {
        "brand": brand,
        "name": recipient_first,
        "first": recipient_first,
        "department": rng.choice(FICTIONAL_HR),
        "sender_name": sender_person if intent.person_sender else brand,
        "sender_first": sender_person.split()[0],
        "signoff": rng.choice(SIGN_OFFS),
    }

    subject = _fill(rng.choice(intent.subjects), ctx, seed, intent)
    greeting = _fill(rng.choice(GREETINGS), ctx, seed, intent)
    opener = _fill(rng.choice(intent.openers), ctx, seed, intent)

    n_paras = _BAND_PARAS[band]
    body_pool = intent.bodies[:]
    rng.shuffle(body_pool)
    paragraphs = [_fill(p, ctx, seed, intent) for p in body_pool[:n_paras]]
    cta = _fill(rng.choice(intent.ctas), ctx, seed, intent)

    # Resolve / count links. Ensure the primary url exists for link-bearing intents.
    lo, hi = intent.n_links
    n_links = rng.randint(lo, hi)
    links: list[str] = []
    if n_links >= 1:
        if "url" not in ctx:
            ctx["url"] = seed.url(brand, suspicious=intent.suspicious_link, intent=intent.url_intent)
        links.append(ctx["url"])
        for _ in range(n_links - 1):
            links.append(seed.url(brand, suspicious=intent.suspicious_link, intent=intent.url_intent))

    # Signature + footer
    signoff = f"{ctx['signoff']},\n{ctx['sender_name']}"
    footer = _fill(rng.choice(intent.footers), ctx, seed, intent) if intent.footers else ""

    body_parts = [greeting, "", opener, ""] + paragraphs + ["", cta, "", signoff]
    if footer:
        body_parts += ["", footer]
    body = "\n".join(part for part in body_parts).strip()

    # Sender address
    if intent.person_sender:
        sender_addr = seed.email_addr(brand, suspicious=intent.suspicious_link, person=sender_person)
        sender_name = sender_person
    else:
        sender_addr = seed.email_addr(brand, suspicious=intent.suspicious_link)
        sender_name = brand

    attachments: list[str] = []
    if intent.attachments and rng.random() < 0.6:
        name = _fill(rng.choice(intent.attachments), ctx, seed, intent)
        if _is_image(name):  # policy: only image attachments are permitted
            attachments.append(name)

    return GeneratedEmail(
        label=intent.label,
        intent=intent.name,
        subject=subject,
        body=body,
        sender_name=sender_name,
        sender_addr=sender_addr,
        recipient=seed.recipient(),
        links=links,
        attachments=attachments,
        brand=brand,
        entity_type="fictional",
        adversarial=intent.adversarial,
        disguise=intent.disguise,
        length_band=band,
        generator="template",
    )


# ===========================================================================
#  Intent library
# ===========================================================================
PHISH_INTENTS = [
    Intent(
        name="document_share",
        label="phish",
        pool=FICTIONAL_TECH,
        suspicious_link=True,
        person_sender=True,
        url_intent="document",
        n_links=(1, 1),
        subjects=[
            'Document shared with you: "{ref} Payment Advice"',
            "{sender_first} shared a file with you",
            "Action required: review the shared document {ref}",
        ],
        openers=[
            "{sender_name} has shared a secure document with you through {brand}.",
            "A new file has been shared with your address and is awaiting review.",
        ],
        bodies=[
            "The document contains payment and deposit details that require your confirmation.",
            "For your security, the file can only be opened after you verify your identity.",
            "This shared link will expire on {date}, so please review it promptly.",
        ],
        ctas=["Open the document here: {url}", "Review and confirm at {url}"],
        footers=["You received this because a file was shared with your address."],
        attachments=["Payment_Advice_{ref}.png", "Scanned_Document_{ref}.jpg"],
    ),
    Intent(
        name="invoice_fraud",
        label="phish",
        pool=FICTIONAL_RETAIL + FICTIONAL_TECH,
        suspicious_link=True,
        person_sender=True,
        url_intent="invoice",
        subjects=[
            "Overdue invoice {ref} — payment required",
            "Final reminder: invoice {ref} for {amount}",
            "Outstanding balance of {amount} on your account",
        ],
        openers=[
            "Our records show invoice {ref} for {amount} remains unpaid.",
            "This is a final reminder regarding an outstanding balance of {amount}.",
        ],
        bodies=[
            "To avoid a late fee, please settle the balance before {date}.",
            "Updated banking details for this payment are available in the portal.",
            "If you have already paid, please disregard this notice.",
        ],
        ctas=["View and pay the invoice: {url}", "Update payment details at {url}"],
        footers=["This is an automated billing notification."],
        attachments=["Invoice_{ref}.png"],
    ),
    Intent(
        name="account_suspension",
        label="phish",
        pool=FICTIONAL_BANKS + FICTIONAL_STREAMING,
        suspicious_link=True,
        url_intent="verify",
        role="security",
        subjects=[
            "Your {brand} account has been temporarily limited",
            "Unusual sign-in detected on your {brand} account",
            "Action required: verify your {brand} account",
        ],
        openers=[
            "We detected unusual activity on your {brand} account and have limited access.",
            "Your {brand} account will be suspended unless it is verified.",
        ],
        bodies=[
            "To restore full access, confirm your identity within 24 hours.",
            "Failure to verify by {date} may result in permanent suspension.",
            "This step helps us keep your account secure.",
        ],
        ctas=["Verify your account now: {url}", "Confirm your identity here: {url}"],
        footers=["{brand} Security Team. Do not reply to this message."],
    ),
    Intent(
        name="mfa_reset",
        label="phish",
        pool=FICTIONAL_TECH,
        suspicious_link=True,
        url_intent="reset",
        role="security",
        subjects=[
            "Your password expires today",
            "Re-authenticate your {brand} mailbox",
            "Security alert: confirm your credentials",
        ],
        openers=[
            "Your {brand} password is set to expire today.",
            "We could not verify your recent sign-in and need you to re-authenticate.",
        ],
        bodies=[
            "Keep your current password by confirming your identity below.",
            "If no action is taken, you may lose access to your mailbox.",
        ],
        ctas=["Keep my password: {url}", "Re-authenticate here: {url}"],
        footers=["This message was sent by the {brand} IT service desk."],
    ),
    Intent(
        name="payroll_redirect",
        label="phish",
        pool=FICTIONAL_HR,
        suspicious_link=True,
        person_sender=True,
        url_intent="login",
        subjects=[
            "Update your direct deposit information",
            "Payroll update required before {date}",
            "Action needed: confirm your banking details",
        ],
        openers=[
            "Our payroll system requires you to confirm your direct deposit details.",
            "Please review your banking information ahead of the next pay run.",
        ],
        bodies=[
            "Updates must be submitted before {date} to take effect this cycle.",
            "Log in with your employee credentials to complete the update.",
        ],
        ctas=["Update direct deposit: {url}", "Confirm banking details: {url}"],
        footers=["Sent by {department}."],
    ),
    Intent(
        name="package_redelivery",
        label="phish",
        pool=FICTIONAL_SHIPPING,
        suspicious_link=True,
        url_intent="track",
        subjects=[
            "Your parcel {ref} could not be delivered",
            "Delivery failed — reschedule required",
            "Pending shipment {ref}: action needed",
        ],
        openers=[
            "We attempted to deliver your parcel {ref} but were unable to complete it.",
            "Your shipment is on hold pending a small redelivery fee of {amount}.",
        ],
        bodies=[
            "Please confirm your address to reschedule delivery.",
            "Unclaimed parcels are returned to sender after {date}.",
        ],
        ctas=["Reschedule delivery: {url}", "Confirm address and pay {amount}: {url}"],
        footers=["{brand} automated delivery notice."],
    ),
]

SPAM_INTENTS = [
    Intent(
        name="weight_loss",
        label="spam",
        pool=FICTIONAL_TECH,
        suspicious_link=False,
        url_intent="deal",
        n_links=(1, 2),
        subjects=[
            "Drop stubborn weight with this nightly habit",
            "This bedtime routine helps burn fat fast",
            "The simple trick everyone is talking about",
        ],
        openers=[
            "Thousands are slimming down with this one simple routine.",
            "You won't believe how easy it is to shed the pounds.",
        ],
        bodies=[
            "No diet, no gym — just a few minutes a day.",
            "Limited stock available at a special price today only.",
            "Join the thousands who already transformed their bodies.",
        ],
        ctas=["See the results here: {url}", "Claim your discount: {url}"],
        footers=["Unsubscribe: {url}"],
    ),
    Intent(
        name="prize_winner",
        label="spam",
        pool=FICTIONAL_RETAIL + FICTIONAL_TECH,
        suspicious_link=False,
        url_intent="deal",
        subjects=[
            "You won a brand-new phone! Claim now",
            "Congratulations {first} — you've been selected!",
            "Your reward of {amount} is waiting",
        ],
        openers=[
            "Congratulations! You have been selected to receive an exclusive reward.",
            "You're today's lucky winner of a premium gift.",
        ],
        bodies=[
            "Simply confirm your details to claim your prize.",
            "This offer is only valid for the next few hours.",
            "No purchase necessary — just follow the link below.",
        ],
        ctas=["Claim your prize: {url}", "Get your reward now: {url}"],
        footers=["You are receiving this promotional email. Opt out: {url}"],
    ),
    Intent(
        name="flash_sale",
        label="spam",
        pool=FICTIONAL_RETAIL,
        suspicious_link=False,
        url_intent="deal",
        n_links=(1, 2),
        subjects=[
            "Flash Sale! 50% off today only",
            "Trending now: top 10 best-selling items you'll love",
            "Exclusive members-only deals inside",
        ],
        openers=[
            "Our biggest sale of the season is here — but not for long.",
            "Hand-picked deals just for you, up to 50% off.",
        ],
        bodies=[
            "Free shipping on orders over {amount}.",
            "Shop the trending items before they sell out.",
            "New markdowns added every hour today.",
        ],
        ctas=["Shop the sale: {url}", "Browse today's deals: {url}"],
        footers=["{brand}. Manage preferences: {url}"],
    ),
    Intent(
        name="crypto_investment",
        label="spam",
        pool=FICTIONAL_TECH,
        suspicious_link=False,
        url_intent="deal",
        subjects=[
            "Turn {amount} into a fortune with this strategy",
            "The investment everyone is talking about",
            "Early access: limited spots remaining",
        ],
        openers=[
            "Smart investors are quietly building wealth with this platform.",
            "An exclusive opportunity has opened up for a limited number of members.",
        ],
        bodies=[
            "Returns like never before — start with as little as {amount}.",
            "Our members report life-changing results.",
            "Spots are filling fast, so act today.",
        ],
        ctas=["Reserve your spot: {url}", "Start investing: {url}"],
        footers=["Promotional content. Unsubscribe: {url}"],
    ),
    Intent(
        name="survey_reward",
        label="spam",
        pool=FICTIONAL_RETAIL + FICTIONAL_STREAMING,
        suspicious_link=False,
        url_intent="deal",
        subjects=[
            "Your recording may be removed soon",
            "Quick survey — get a {amount} gift card",
            "We value your opinion (reward inside)",
        ],
        openers=[
            "Complete a short survey and receive a reward as our thanks.",
            "Your feedback could earn you an exclusive gift card.",
        ],
        bodies=[
            "It only takes two minutes to complete.",
            "Rewards are limited and issued on a first-come basis.",
        ],
        ctas=["Take the survey: {url}", "Claim your gift card: {url}"],
        footers=["You may unsubscribe at any time: {url}"],
    ),
]

LEGIT_INTENTS = [
    Intent(
        name="meeting_invite",
        label="legit",
        pool=FICTIONAL_TECH,
        suspicious_link=False,
        person_sender=True,
        url_intent="login",
        n_links=(0, 1),
        subjects=[
            "Invitation: project sync on {date}",
            "Meeting request — {date}",
            "Agenda for our {date} review",
        ],
        openers=[
            "I'd like to schedule a short sync to review progress.",
            "Please find the agenda for our upcoming meeting below.",
        ],
        bodies=[
            "Proposed time is 30 minutes; let me know if that works for you.",
            "We'll cover open items and next steps for the project.",
            "Feel free to add topics you'd like to discuss.",
        ],
        ctas=["Let me know your availability.", "Reply with a time that suits you."],
        footers=["{sender_name}\n{department}"],
    ),
    Intent(
        name="order_receipt",
        label="legit",
        pool=FICTIONAL_RETAIL,
        suspicious_link=False,
        url_intent="track",
        subjects=[
            "Your order {order} is confirmed",
            "Receipt for order {order}",
            "Thanks for your purchase ({order})",
        ],
        openers=[
            "Thank you for your order. Here is your confirmation.",
            "We've received your order and are getting it ready.",
        ],
        bodies=[
            "Order total: {amount}. Your full receipt is shown below for your records.",
            "You'll receive a shipping update once your items are on the way.",
            "Estimated delivery is by {date}.",
        ],
        ctas=["Track your order: {url}", "View order details: {url}"],
        footers=["Questions? Reply to this email and our team will help."],
    ),
    Intent(
        name="it_maintenance",
        label="legit",
        pool=FICTIONAL_TECH,
        suspicious_link=False,
        url_intent="login",
        n_links=(0, 1),
        subjects=[
            "Scheduled maintenance on {date}",
            "Planned downtime notification",
            "Service update: brief interruption on {date}",
        ],
        openers=[
            "We will be performing scheduled maintenance to improve service.",
            "Please be aware of planned downtime affecting some services.",
        ],
        bodies=[
            "Maintenance is planned for {date} and should last about an hour.",
            "No action is required on your part.",
            "We apologize for any inconvenience this may cause.",
        ],
        ctas=["See the status page for updates.", "Contact the help desk with questions."],
        footers=["{department} — Internal IT"],
    ),
    Intent(
        name="hr_policy",
        label="legit",
        pool=FICTIONAL_HR,
        suspicious_link=False,
        person_sender=True,
        url_intent="login",
        n_links=(0, 1),
        subjects=[
            "Updated employee guidelines",
            "Reminder: complete your annual review by {date}",
            "New policy effective {date}",
        ],
        openers=[
            "Please review the updated guidelines at your convenience.",
            "This is a friendly reminder about an upcoming deadline.",
        ],
        bodies=[
            "The changes take effect on {date}.",
            "A summary of the updates is available on the company intranet.",
            "Reach out to {department} if you have any questions.",
        ],
        ctas=["Review the guidelines when you have a moment.", "Let us know if you have questions."],
        footers=["{sender_name}\n{department}"],
    ),
    Intent(
        name="shipping_update",
        label="legit",
        pool=FICTIONAL_SHIPPING + FICTIONAL_RETAIL,
        suspicious_link=False,
        url_intent="track",
        subjects=[
            "Your order {order} has shipped",
            "On its way: order {order}",
            "Shipping update for {order}",
        ],
        openers=[
            "Good news — your order is on its way.",
            "Your package has left our facility.",
        ],
        bodies=[
            "Estimated delivery is by {date}.",
            "You can follow your package with the tracking link below.",
        ],
        ctas=["Track your shipment: {url}", "View tracking details: {url}"],
        footers=["Thanks for shopping with {brand}."],
    ),
    Intent(
        name="newsletter",
        label="legit",
        pool=FICTIONAL_TECH + FICTIONAL_RETAIL,
        suspicious_link=False,
        url_intent="unsubscribe",
        n_links=(1, 2),
        subjects=[
            "{brand} monthly update",
            "What's new this month at {brand}",
            "Your {brand} newsletter",
        ],
        openers=[
            "Here's a roundup of what's new this month.",
            "We've gathered a few updates we think you'll find useful.",
        ],
        bodies=[
            "Read our latest articles and product notes.",
            "Thanks for being part of our community.",
        ],
        ctas=["Read more: {url}", "Visit the blog: {url}"],
        footers=["You're receiving this newsletter as a subscriber. Unsubscribe: {url}"],
    ),
]

INTENTS: dict[str, list[Intent]] = {
    "phish": PHISH_INTENTS,
    "spam": SPAM_INTENTS,
    "legit": LEGIT_INTENTS,
}


# ===========================================================================
#  Adversarial intent library  (true label != surface style)
#  - phish that READS like ordinary, friendly business mail (evasive)
#  - legit that READS like spam or phishing (false-positive bait)
#  These keep their TRUE label; the pipeline relaxes its consistency/heuristic
#  gates for them so they survive to challenge a naive detector.
# ===========================================================================
ADVERSARIAL_PHISH = [
    Intent(
        name="phish_meeting_followup", label="phish", pool=FICTIONAL_TECH,
        suspicious_link=True, person_sender=True, url_intent="document",
        adversarial=True, disguise="looks_legit", n_links=(1, 1),
        subjects=[
            "Notes from today's sync",
            "Following up - quick doc to review",
            "Recap and next steps",
        ],
        openers=[
            "Hi {first}, great chatting earlier today.",
            "Hi {first}, thanks for taking the time to meet.",
        ],
        bodies=[
            "I've put the notes and action items in a shared doc.",
            "Whenever you get a moment, take a look and let me know your thoughts.",
            "No rush at all - just want to keep us aligned.",
        ],
        ctas=["Here's the doc: {url}", "Shared notes: {url}"],
        footers=["{sender_name}\n{brand}"],
    ),
    Intent(
        name="phish_doc_review", label="phish", pool=FICTIONAL_TECH,
        suspicious_link=True, person_sender=True, url_intent="document",
        adversarial=True, disguise="looks_legit",
        subjects=[
            "Quick review when you can",
            "Your input on the Q3 budget",
            "Could you take a look?",
        ],
        openers=[
            "Hi {first}, hope your week is going well.",
            "Hi {first}, sorry to bother you with this.",
        ],
        bodies=[
            "Could you review this document when you get a chance?",
            "Your feedback would be really helpful before we finalize.",
            "Thanks so much in advance.",
        ],
        ctas=["Document link: {url}", "You can review it here: {url}"],
        footers=["Thanks,\n{sender_name}"],
    ),
    Intent(
        name="phish_brand_update", label="phish", pool=FICTIONAL_TECH + FICTIONAL_RETAIL,
        suspicious_link=True, url_intent="login",
        adversarial=True, disguise="looks_legit", n_links=(1, 1),
        subjects=[
            "{brand} product update",
            "This month at {brand}",
            "A few updates for you",
        ],
        openers=[
            "Here's a short roundup of what's new this month.",
            "We wanted to share a few updates with you.",
        ],
        bodies=[
            "Read about our latest improvements and tips.",
            "Thanks for being a valued customer.",
        ],
        ctas=["Learn more: {url}", "See what's new: {url}"],
        footers=["{brand} Team. Manage your preferences: {url}"],
    ),
    Intent(
        name="phish_receipt_confirm", label="phish", pool=FICTIONAL_RETAIL,
        suspicious_link=True, url_intent="invoice",
        adversarial=True, disguise="looks_legit",
        subjects=[
            "Your receipt for order {order}",
            "Thanks for your purchase",
            "Order {order} confirmation",
        ],
        openers=[
            "Thank you for your recent order.",
            "Your order has been received and is being processed.",
        ],
        bodies=[
            "You can view your full receipt online at any time.",
            "Please confirm your details so we can complete processing.",
        ],
        ctas=["View your receipt: {url}", "Confirm your order: {url}"],
        footers=["{brand} Customer Care"],
    ),
]

ADVERSARIAL_LEGIT = [
    Intent(
        name="legit_password_notice", label="legit", pool=FICTIONAL_TECH,
        suspicious_link=False, url_intent="reset", role="security",
        adversarial=True, disguise="looks_phish",
        subjects=[
            "Your {brand} password expires in 3 days",
            "Action required: password expiry reminder",
            "Reminder: update your password by {date}",
        ],
        openers=[
            "This is an automated reminder from the {brand} IT service desk.",
            "As part of our routine security policy, your password is due to expire.",
        ],
        bodies=[
            "Please update it through the official company portal before {date}.",
            "If you have already updated it, no further action is needed.",
            "For help, contact the IT service desk directly.",
        ],
        ctas=["Update your password on the company portal: {url}", "Reset via the portal: {url}"],
        footers=["{brand} IT Service Desk"],
    ),
    Intent(
        name="legit_payroll_confirm", label="legit", pool=FICTIONAL_HR,
        suspicious_link=False, url_intent="login",
        adversarial=True, disguise="looks_phish",
        subjects=[
            "Action required: confirm your direct deposit by {date}",
            "Payroll: verify your banking details",
            "Please review your direct deposit before payday",
        ],
        openers=[
            "Our payroll system shows your direct deposit details need confirmation for this cycle.",
            "Ahead of the next pay run, please review your banking information.",
        ],
        bodies=[
            "Sign in to the HR portal to review and confirm.",
            "This must be completed before {date} to take effect.",
        ],
        ctas=["Review in the HR portal: {url}", "Confirm details: {url}"],
        footers=["Sent by {department}"],
    ),
    Intent(
        name="legit_flash_sale", label="legit", pool=FICTIONAL_RETAIL,
        suspicious_link=False, url_intent="deal",
        adversarial=True, disguise="looks_spam", n_links=(1, 2),
        subjects=[
            "\u26a1 50% OFF ENDS TONIGHT - don't miss out!",
            "\U0001f525 Final hours: your {brand} sale",
            "LAST CHANCE: 50% off everything today",
        ],
        openers=[
            "Our biggest sale of the year ends at midnight!",
            "Hurry - these deals won't last long!",
        ],
        bodies=[
            "Use code SAVE50 at checkout.",
            "FREE shipping on all orders today only.",
            "Shop now before it's all gone!",
        ],
        ctas=["Shop the sale: {url}", "Grab your deals: {url}"],
        footers=["{brand}. Unsubscribe anytime: {url}"],
    ),
    Intent(
        name="legit_invoice_due", label="legit", pool=FICTIONAL_RETAIL + FICTIONAL_TECH,
        suspicious_link=False, url_intent="invoice",
        adversarial=True, disguise="looks_phish",
        subjects=[
            "Invoice {ref} for {amount} is due {date}",
            "Your {brand} invoice is ready",
            "Payment reminder: invoice {ref}",
        ],
        openers=[
            "Thank you for your business. Invoice {ref} is now available.",
            "This is a reminder that invoice {ref} is due soon.",
        ],
        bodies=[
            "The balance of {amount} is due by {date}.",
            "You can pay securely through your account portal.",
        ],
        ctas=["View and pay your invoice: {url}", "Pay securely: {url}"],
        footers=["{brand} Billing"],
    ),
]

ADVERSARIAL_SPAM = [
    Intent(
        name="spam_personal_rec", label="spam", pool=FICTIONAL_RETAIL + FICTIONAL_TECH,
        suspicious_link=False, url_intent="deal",
        adversarial=True, disguise="looks_legit",
        subjects=[
            "Thought you might like this",
            "Something I wanted to share",
            "A quick recommendation",
        ],
        openers=[
            "Hi there, I came across something I think you'd find useful.",
            "Hope you're doing well - wanted to pass this along.",
        ],
        bodies=[
            "It's helped a lot of people and might be worth a look.",
            "No pressure, just sharing in case it's helpful.",
        ],
        ctas=["Take a look here: {url}", "More details: {url}"],
        footers=["To stop receiving these, unsubscribe: {url}"],
    ),
    Intent(
        name="spam_plain_update", label="spam", pool=FICTIONAL_TECH,
        suspicious_link=False, url_intent="unsubscribe",
        adversarial=True, disguise="looks_legit", n_links=(1, 1),
        subjects=[
            "A small update from our team",
            "Checking in",
            "Our latest note",
        ],
        openers=[
            "We just wanted to keep you in the loop with a quick note.",
            "Here's a brief update we thought you'd appreciate.",
        ],
        bodies=[
            "Nothing urgent - just sharing what we've been working on.",
            "Thanks for reading, and have a great day.",
        ],
        ctas=["Read more if you're interested: {url}", "Details here: {url}"],
        footers=["Unsubscribe: {url}"],
    ),
]

ADVERSARIAL_INTENTS: dict[str, list[Intent]] = {
    "phish": ADVERSARIAL_PHISH,
    "spam": ADVERSARIAL_SPAM,
    "legit": ADVERSARIAL_LEGIT,
}


class TemplateGenerator:
    """Generates emails for a class by sampling intents and length bands."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.seed_bank = SeedBank(self.rng)

    def intents(self, label: str) -> list[Intent]:
        """Normal (style-matches-label) intents for a class."""
        return INTENTS[label]

    def adversarial_intents(self, label: str) -> list[Intent]:
        """Disguised (style-mismatches-label) intents for a class."""
        return ADVERSARIAL_INTENTS.get(label, [])

    def generate(self, label: str, intent: Intent | None = None) -> GeneratedEmail:
        intent = intent if intent is not None else self.rng.choice(INTENTS[label])
        band = self.rng.choices(["short", "medium", "long"], weights=[0.25, 0.5, 0.25])[0]
        return render(intent, self.seed_bank, self.rng, band)

    def generate_many(self, label: str, n: int) -> list[GeneratedEmail]:
        return [self.generate(label) for _ in range(n)]
