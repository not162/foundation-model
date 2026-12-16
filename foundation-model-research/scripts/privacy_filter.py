"""Practical PII, secret, credential, and log redaction helpers."""

from __future__ import annotations

import re
from typing import Iterable


PATTERNS = (
    ("email", re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")),
    ("indonesia_phone", re.compile(r"\b(?:\+62|62|0)8\d{8,12}\b")),
    ("indonesia_id", re.compile(r"\b\d{16}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("api_key", re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password)\b\s*[:=]\s*\S+")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-Z0-9._~+/=-]+")),
)


def redact_sensitive_text(text: str) -> tuple[str, list[str]]:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    redacted = text
    detected: list[str] = []
    for label, pattern in PATTERNS:
        if pattern.search(redacted):
            detected.append(label)
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted, sorted(set(detected))


def safe_log_message(text: str) -> str:
    redacted = re.sub(
        r"(?:[A-Za-z]:\\|\\\\)[^\r\n\t ]+|/(?:[^\r\n\t ]+)",
        "[REDACTED_PATH]",
        text,
    )
    redacted, _ = redact_sensitive_text(redacted)
    return redacted
