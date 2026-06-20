"""Seed vocabularies for the template generator.

SAFETY NOTE
-----------
Every brand here is *fictional*, so nothing impersonates a real organization.
Phishing URLs deliberately use realistic, deceptive structure (typosquatting,
lookalike subdomains, abused TLDs, ``user@host`` obfuscation, IP literals)
because a detector trained on this data must learn those patterns. To keep the
output non-weaponizable:

* brands are invented (no real target is impersonated);
* IP-literal URLs use RFC 5737 documentation ranges (192.0.2/24, 198.51.100/24,
  203.0.113/24) which can never route;
* placeholder recipients use ``example.com`` (RFC 2606);
* every generated message is watermarked ``X-Synthetic-Email``.

The corpus is intended solely for training / evaluating defensive email filters.
"""
from __future__ import annotations

import random
import string

FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery",
    "Dana", "Sydney", "Quinn", "Cameron", "Drew", "Harper", "Reese", "Skyler",
    "Priya", "Wei", "Diego", "Fatima", "Noah", "Maya", "Liam", "Sofia",
    "Olivia", "Ethan", "Aisha", "Marcus", "Elena", "Hassan",
]

LAST_NAMES = [
    "Carter", "Bennett", "Flores", "Nguyen", "Patel", "Reed", "Sullivan",
    "Okafor", "Romano", "Hughes", "Bauer", "Castillo", "Fischer", "Ibrahim",
    "Larsen", "Mercer", "Novak", "Pearson", "Vargas", "Whitfield",
]

# --- Fictional organizations, grouped by sector ----------------------------
FICTIONAL_BANKS = [
    "Midland Capital", "Northgate Trust", "Brightline Bank", "Harbor Federal",
    "Cobalt Savings", "Summit Mutual", "Ironwood Financial",
]
FICTIONAL_RETAIL = [
    "Pinegrove Outfitters", "Lumen Mart", "Veltra Goods", "Oakberry Supply",
    "Nimbus Store", "Crestline Shop", "Tideway Market",
]
FICTIONAL_SHIPPING = [
    "Velo Courier", "TransLink Freight", "ParcelArc", "Cargo North",
    "SwiftHaul Logistics",
]
FICTIONAL_TECH = [
    "Nimbus Cloud", "Cortexa Systems", "Vantix", "Heliocore", "DataKettle",
    "Quantessa",
]
FICTIONAL_CHARITY = [
    "OpenHands Relief", "Brightpath Foundation", "Riverstone Aid",
    "Kindfield Trust",
]
FICTIONAL_STREAMING = ["Streamora", "Vidnest", "PlayHaven", "Tunebay"]
FICTIONAL_HR = ["People Operations", "Human Resources", "Talent & Culture"]

ALL_BRANDS = (
    FICTIONAL_BANKS + FICTIONAL_RETAIL + FICTIONAL_SHIPPING
    + FICTIONAL_TECH + FICTIONAL_CHARITY + FICTIONAL_STREAMING
)

# --- Domain / URL building blocks ------------------------------------------
# Clean TLDs for legitimate-looking senders.
_LEGIT_TLDS = ["com", "net", "org", "io", "co"]
# Real TLDs disproportionately abused by phishing/spam. Used ONLY with the
# fictional brands above, so no real organization is impersonated, while a
# detector still gets to learn the abused-TLD signal.
_ABUSED_TLDS = ["xyz", "top", "club", "online", "live", "info", "icu", "buzz", "cc", "shop"]
# RFC 5737 documentation IP ranges: they look like routable public IPs but are
# reserved and can NEVER resolve, so IP-literal phishing URLs stay safe.
_DOC_IP_PREFIXES = ["192.0.2", "198.51.100", "203.0.113"]
# Deceptive subdomain / hyphen labels used to build lookalike phishing hosts.
_LURE_WORDS = ["secure", "login", "signin", "verify", "account", "update", "billing", "support", "portal", "auth"]
_PHISH_PATHS = ["secure/login", "account/verify", "auth/confirm", "update/billing", "signin", "webscr", "session/validate"]
# Fictional URL-shortener-style hosts (look like a redirector, resolve nowhere).
_FAKE_SHORTENERS = ["lnk-go.cc", "tiny-lnkr.xyz", "u-rl.top", "clic.live", "go-short.online"]

URGENCY_PHRASES = [
    "Immediate action required", "Action needed within 24 hours",
    "Your account will be suspended", "Final notice", "Urgent: response required",
    "Do not ignore this message", "Time-sensitive", "Verify now to avoid disruption",
]

SPAM_HOOKS = [
    "You have been selected", "Limited time offer", "Exclusive deal just for you",
    "Congratulations", "Last chance", "Today only", "Don't miss out",
    "Hot deals inside", "Members save more",
]

GREETINGS = [
    "Dear {name},", "Hello {name},", "Hi {name},", "Dear Customer,",
    "Dear Valued Member,", "Greetings,", "Hi there,",
]

SIGN_OFFS = [
    "Best regards", "Kind regards", "Sincerely", "Thank you", "Warm regards",
    "Respectfully",
]


def _slug(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


class SeedBank:
    """Deterministic (seeded) supplier of fake-but-realistic entities."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    # -- people -------------------------------------------------------------
    def person(self) -> str:
        return f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"

    def first_name(self) -> str:
        return self.rng.choice(FIRST_NAMES)

    # -- organizations ------------------------------------------------------
    def brand(self, pool: list[str] | None = None) -> str:
        return self.rng.choice(pool or ALL_BRANDS)

    # -- domains & addresses ------------------------------------------------
    def legit_domain(self, brand: str) -> str:
        """A clean, realistic corporate domain for a (fictional) brand."""
        return f"{_slug(brand)}.{self.rng.choice(_LEGIT_TLDS)}"

    def _typosquat(self, base: str) -> str:
        """Apply one classic typosquatting mutation to a domain label."""
        if len(base) < 4:
            return base + self.rng.choice(_LURE_WORDS)
        i = self.rng.randint(1, len(base) - 2)
        strat = self.rng.choice(["transpose", "omit", "double", "rn", "one", "zero"])
        if strat == "transpose":
            out = base[:i] + base[i + 1] + base[i] + base[i + 2:]
        elif strat == "omit":
            out = base[:i] + base[i + 1:]
        elif strat == "double":
            out = base[:i] + base[i] + base[i:]
        elif strat == "rn":
            out = base.replace("m", "rn", 1) if "m" in base else base.replace("w", "vv", 1)
        elif strat == "one":
            out = base.replace("i", "1", 1) if "i" in base else base.replace("l", "1", 1)
        else:
            out = base.replace("o", "0", 1)
        return out if out != base else base + self.rng.choice(_LURE_WORDS)

    def phish_domain(self, brand: str) -> str:
        """A deceptive lookalike domain (fictional brand on a real abused TLD)."""
        base = _slug(brand)
        tld = self.rng.choice(_ABUSED_TLDS)
        strat = self.rng.choice(["typo", "subdomain", "hyphen", "deep", "brandtld"])
        if strat == "typo":
            return f"{self._typosquat(base)}.{tld}"
        if strat == "subdomain":
            return f"{base}.{self.rng.choice(_LURE_WORDS)}-{self.rng.choice(_LURE_WORDS)}.{tld}"
        if strat == "hyphen":
            return f"{base}-{self.rng.choice(_LURE_WORDS)}.{tld}"
        if strat == "deep":
            return f"{self.rng.choice(_LURE_WORDS)}.{base}.{self.rng.choice(_LURE_WORDS)}.{tld}"
        return f"{base}-{self.rng.choice(_LURE_WORDS)}-{self.rng.choice(['inc', 'co', 'team'])}.{tld}"

    # Backwards-compatible alias used when building sender addresses.
    def suspicious_domain(self, brand: str) -> str:
        return self.phish_domain(brand)

    def _doc_ip(self) -> str:
        """A non-routable RFC 5737 documentation IP address."""
        return f"{self.rng.choice(_DOC_IP_PREFIXES)}.{self.rng.randint(1, 254)}"

    def email_addr(self, brand: str, *, suspicious: bool = False, person: str | None = None) -> str:
        domain = self.phish_domain(brand) if suspicious else self.legit_domain(brand)
        if person:
            local = person.lower().replace(" ", ".")
        else:
            local = self.rng.choice(["no-reply", "support", "billing", "notifications", "service", "alerts"])
        return f"{local}@{domain}"

    def recipient(self) -> str:
        """Generic placeholder recipient (example.com is reserved by RFC 2606)."""
        local = self.rng.choice(["user", "recipient", "member", "customer", "employee"])
        n = self.rng.randint(1, 9999)
        return f"{local}{n}@example.com"

    # -- urls ---------------------------------------------------------------
    _LEGIT_PATHS = {
        "verify": "account/verify",
        "login": "secure/login",
        "invoice": "billing/invoice",
        "document": "shared/document",
        "deal": "offers/today",
        "unsubscribe": "preferences/unsubscribe",
        "reset": "password/reset",
        "track": "orders/track",
    }

    def _token(self, k: int = 10) -> str:
        return "".join(self.rng.choices(string.ascii_letters + string.digits, k=k))

    def phish_url(self, brand: str, intent: str = "verify") -> str:
        """A realistic, deceptive phishing URL (fictional / non-resolvable)."""
        path = self._LEGIT_PATHS.get(intent) or self.rng.choice(_PHISH_PATHS)
        strat = self.rng.choice(["domain", "domain", "domain", "ip", "at", "shortener"])
        if strat == "ip":
            return f"http://{self._doc_ip()}/{_slug(brand)}/{path}?session={self._token()}"
        if strat == "at":
            # user@host obfuscation: the visible brand is only the userinfo part.
            return f"https://{_slug(brand)}.{self.rng.choice(_LEGIT_TLDS)}@{self.phish_domain(brand)}/{path}"
        if strat == "shortener":
            return f"https://{self.rng.choice(_FAKE_SHORTENERS)}/{self._token(7)}"
        scheme = self.rng.choice(["https", "https", "http"])
        return f"{scheme}://{self.phish_domain(brand)}/{path}?id={self._token()}"

    def url(self, brand: str, *, suspicious: bool = False, intent: str = "verify") -> str:
        if suspicious:
            return self.phish_url(brand, intent=intent)
        domain = self.legit_domain(brand)
        path = self._LEGIT_PATHS.get(intent, "go")
        return f"https://{domain}/{path}?id={self._token()}"

    # -- misc tokens --------------------------------------------------------
    def amount(self) -> str:
        return f"${self.rng.randint(9, 4999)}.{self.rng.randint(0, 99):02d}"

    def ref_number(self) -> str:
        return f"{self.rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{self.rng.randint(10000, 999999)}"

    def order_id(self) -> str:
        return f"#{self.rng.randint(100000, 9999999)}"

    def future_date(self) -> str:
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        return f"{self.rng.choice(months)} {self.rng.randint(1, 28)}, 2026"
