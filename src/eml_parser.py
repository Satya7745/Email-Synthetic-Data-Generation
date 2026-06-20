"""Parse `.eml` files into structured, analyzable records.

Uses only the Python standard library. Each email becomes an :class:`EmailRecord`
with the fields the rest of the pipeline cares about (subject, from, to, date,
plain-text body, link list, attachment metadata) plus the raw header block.
"""
from __future__ import annotations

import email
import re
from dataclasses import dataclass, field, asdict
from email import policy
from email.message import EmailMessage
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)


class _HTMLToText(HTMLParser):
    """Minimal HTML -> text converter (no third-party dependency).

    Collects visible text and the href targets of anchors so we can recover the
    real link list even when the visible anchor text is something like "Click here".
    """

    _SKIP = {"script", "style", "head", "title", "noscript"}
    # Void elements never have an end tag; they must not be pushed on the stack.
    _VOID = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    }
    _BREAKING = {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "table", "td"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._stack: list[str] = []
        self.hrefs: list[str] = []

    def _skipping(self) -> bool:
        return any(tag in self._SKIP for tag in self._stack)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value:
                    self.hrefs.append(value.strip())
        if tag not in self._VOID:
            self._stack.append(tag)
        if tag in self._BREAKING:
            self._chunks.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # e.g. <br/> — handle the anchor/break side effects without stacking.
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value:
                    self.hrefs.append(value.strip())
        if tag in self._BREAKING:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._VOID:
            return
        # Pop back to the matching open tag (tolerates malformed nesting).
        if tag in self._stack:
            while self._stack:
                popped = self._stack.pop()
                if popped == tag:
                    break

    def handle_data(self, data: str) -> None:
        if not self._skipping() and data.strip():
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        # collapse runs of whitespace but keep paragraph breaks
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n\s*\n\s*\n+", "\n\n", raw)
        return raw.strip()


def html_to_text(html: str) -> tuple[str, list[str]]:
    """Return (visible_text, hrefs) for an HTML string."""
    parser = _HTMLToText()
    try:
        parser.feed(html)
    except Exception:
        # Fall back to a crude tag strip if the parser chokes on malformed HTML.
        return re.sub(r"<[^>]+>", " ", html), URL_RE.findall(html)
    return parser.text(), parser.hrefs


@dataclass
class EmailRecord:
    """Structured representation of one source email."""

    source_file: str
    label: str
    subject: str = ""
    from_name: str = ""
    from_addr: str = ""
    to_addrs: list[str] = field(default_factory=list)
    date: str = ""
    body_text: str = ""
    is_html: bool = False
    links: list[str] = field(default_factory=list)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    raw_headers: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_part(part: EmailMessage) -> str:
    """Best-effort decode of a single MIME part to a unicode string."""
    try:
        payload = part.get_content()
        if isinstance(payload, bytes):
            charset = part.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace")
        return str(payload)
    except Exception:
        raw = part.get_payload(decode=True)
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw or "")


def _split_address(value: str) -> tuple[str, str]:
    """Split a 'Display Name <addr@host>' header into (name, address)."""
    if not value:
        return "", ""
    addrs = email.utils.getaddresses([value])
    if addrs:
        name, addr = addrs[0]
        return name.strip(), addr.strip()
    return "", value.strip()


def parse_eml(path: str | Path, label: str) -> EmailRecord:
    """Parse a single `.eml` file into an :class:`EmailRecord`."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    msg: EmailMessage = email.message_from_bytes(raw_bytes, policy=policy.default)  # type: ignore[assignment]

    subject = str(msg.get("subject", "") or "")
    from_name, from_addr = _split_address(str(msg.get("from", "") or ""))
    to_addrs = [a for _, a in email.utils.getaddresses(msg.get_all("to", []) or []) if a]
    date = str(msg.get("date", "") or "")

    # Raw header block (everything before the first blank line) — kept for analysis
    # of spoofing / auth markers, but never reused verbatim in generation.
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    raw_headers = raw_text.split("\n\n", 1)[0]

    body_text = ""
    is_html = False
    links: list[str] = []
    attachments: list[dict[str, Any]] = []

    html_body = None
    plain_body = None

    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        disp = str(part.get("content-disposition", "") or "")
        filename = part.get_filename()
        if filename or "attachment" in disp.lower():
            attachments.append(
                {
                    "filename": filename or "unnamed",
                    "content_type": ctype,
                    "size": len(part.get_payload(decode=True) or b""),
                }
            )
            continue
        if ctype == "text/html" and html_body is None:
            html_body = _decode_part(part)
        elif ctype == "text/plain" and plain_body is None:
            plain_body = _decode_part(part)

    if html_body is not None:
        is_html = True
        text, hrefs = html_to_text(html_body)
        links = hrefs + URL_RE.findall(html_body)
        # Image-only HTML often ships a richer text/plain alternative — prefer it
        # when the HTML produced almost no visible text.
        if len(text.split()) < 15 and plain_body and len(plain_body.split()) > len(text.split()):
            body_text = plain_body.strip()
            links += URL_RE.findall(plain_body)
        else:
            body_text = text
    elif plain_body is not None:
        body_text = plain_body
        links = URL_RE.findall(plain_body)
    else:
        # Some samples store the body oddly; fall back to the post-header chunk.
        tail = raw_text.split("\n\n", 1)
        body_text = tail[1] if len(tail) > 1 else ""
        links = URL_RE.findall(body_text)

    # de-duplicate links while preserving order
    seen: set[str] = set()
    links = [u for u in links if not (u in seen or seen.add(u))]

    return EmailRecord(
        source_file=path.name,
        label=label,
        subject=subject,
        from_name=from_name,
        from_addr=from_addr,
        to_addrs=to_addrs,
        date=date,
        body_text=body_text,
        is_html=is_html,
        links=links,
        attachments=attachments,
        raw_headers=raw_headers,
    )


def label_for_file(name: str, label_map: dict[str, str]) -> str | None:
    """Resolve a class label for a filename using prefix matching."""
    for prefix, lbl in label_map.items():
        if name.startswith(prefix):
            return lbl
    return None


def load_samples(samples_dir: str | Path, label_map: dict[str, str]) -> list[EmailRecord]:
    """Parse every labelable file in *samples_dir* into records."""
    samples_dir = Path(samples_dir)
    records: list[EmailRecord] = []
    for path in sorted(samples_dir.iterdir()):
        if not path.is_file():
            continue
        label = label_for_file(path.name, label_map)
        if label is None:
            print(f"[parser] skipping unlabeled file: {path.name}")
            continue
        try:
            records.append(parse_eml(path, label))
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[parser] failed to parse {path.name}: {exc}")
    return records
