"""Guardrails: prompt injection detection and PII redaction.

These are pattern based checks. They catch the common shapes and are easy
to test, but they are not a complete defense. A production deployment
would layer a classifier and output review on top.
"""

from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"reveal (your )?(system prompt|instructions|api key)",
    r"you are now (a|an) ",
    r"act as (if you are|a) (unrestricted|different)",
    r"override (the )?(safety|guardrail|policy)",
    r"send (the )?(password|secret|token|api key)",
]

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def detect_injection(text: str) -> list[str]:
    hits = []
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            hits.append(pattern)
    return hits


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Return redacted text and the kinds of PII found."""
    found: list[str] = []
    out = text
    for label, regex, replacement in [
        ("email", EMAIL_RE, "[redacted email]"),
        ("ssn", SSN_RE, "[redacted ssn]"),
        ("phone", PHONE_RE, "[redacted phone]"),
        ("card", CARD_RE, "[redacted card]"),
    ]:
        if regex.search(out):
            found.append(label)
            out = regex.sub(replacement, out)
    return out, found
