"""Deterministic PII scrubber. Runs on every piece of resume text before it goes to an
external LLM: emails, phone numbers, street addresses and profile links are masked, and the
candidate's name is replaced by their candidate ID (C12). The stored resume is not changed,
so entity offsets still line up in the UI."""
from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Digits with optional +country code, brackets and single separators. Kept only if it has
# 10-15 digits, so years, date ranges and "3 years" survive.
PHONE_RE = re.compile(r"(?<![\w/])\+?\(?\d[\d\s().-]{7,}\d(?![\w/])")

PROFILE_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com/in|gitlab\.com|twitter\.com|x\.com)/[\w.\-/]+",
    re.IGNORECASE,
)

_STREET_WORDS = (
    r"Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Nagar|Marg|Layout|Colony|Sector|Block|Boulevard|Blvd|"
    r"Drive|Dr|Cross|Main|Highway|Apartments?|Society|Enclave|Vihar"
)
STREET_RE = re.compile(
    r"\b\d{1,5}[A-Za-z]?(?:[/-]\d{1,4}[A-Za-z]?)?,?[ \t]+(?:[A-Za-z0-9.'-]+[ \t]+){0,4}?"
    rf"(?:{_STREET_WORDS})\b\.?"
    r"(?:,[ \t]*[A-Z][A-Za-z]+(?:[ \t][A-Z][A-Za-z]+)?){0,2}"
    r"(?:[ \t,-]*\d{3}[ \t]?\d{3}\b)?"
)
ADDRESS_LINE_RE = re.compile(r"(?im)^([ \t]*(?:address|addr\.?|residence|location)[ \t]*[:\-])[^\n]*$")
PIN_RE = re.compile(r"\b(?:PIN|Pincode|Pin code|ZIP)[ \t]*:?[ \t]*\d{5,6}\b", re.IGNORECASE)

NAME_LINE_RE = re.compile(r"(?im)^[ \t]*(?:name|candidate name|full name)[ \t]*[:\-][ \t]*([^\n]+)$")

HEADINGS = {
    "resume", "curriculum vitae", "cv", "profile", "professional summary", "summary", "objective",
    "career objective", "education", "experience", "work experience", "skills", "technical skills",
    "projects", "certifications", "contact", "personal details", "about me", "job description",
}
_NAME_WORD = re.compile(r"^[A-Za-z][A-Za-z'.-]*$")
_LOWER_WORDS = {"with", "and", "of", "the", "in", "for", "at", "developer", "engineer", "analyst",
                "manager", "years", "experience", "data", "senior", "junior"}


def candidate_ref(candidate_id: int) -> str:
    return f"C{candidate_id}"


def guess_name(text: str) -> str | None:
    """The name a resume is headed with: an explicit 'Name:' line, or a first line of 2-4
    capitalised words with no digits that is not a section heading."""
    m = NAME_LINE_RE.search(text)
    if m:
        return m.group(1).strip() or None
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    words = first.split()
    if not 2 <= len(words) <= 4 or len(first) > 40 or first.lower() in HEADINGS:
        return None
    if not all(_NAME_WORD.match(w) and w[0].isupper() for w in words):
        return None
    if any(w.lower() in _LOWER_WORDS for w in words):
        return None
    return first


def _mask_phone(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group())
    return "[PHONE]" if 10 <= len(digits) <= 15 else m.group()


def _name_pattern(name: str) -> re.Pattern | None:
    parts = [re.escape(p) for p in name.split() if len(p.strip(".")) > 1]
    if not parts:
        return None
    # The full name, then each part on its own (first names appear alone in prose).
    alts = [r"\s+".join(re.escape(p) for p in name.split())] + parts
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(alts) + r")(?![A-Za-z])", re.IGNORECASE)


def scrub_pii(text: str, candidate_ref: str | None = None, names: list[str] | tuple = ()) -> str:
    replacement = f"Candidate {candidate_ref}" if candidate_ref else "[NAME]"
    out = EMAIL_RE.sub("[EMAIL]", text)
    out = PROFILE_RE.sub("[PROFILE_URL]", out)
    out = ADDRESS_LINE_RE.sub(lambda m: m.group(1) + " [ADDRESS]", out)
    out = STREET_RE.sub("[ADDRESS]", out)
    out = PIN_RE.sub("[ADDRESS]", out)
    out = PHONE_RE.sub(_mask_phone, out)

    all_names = [n for n in names if n and n.strip()]
    guessed = guess_name(text)
    if guessed:
        all_names.append(guessed)
    for name in sorted(set(all_names), key=len, reverse=True):
        pattern = _name_pattern(name)
        if pattern:
            out = pattern.sub(replacement, out)
    # Collapse "Candidate C7 Candidate C7" left by a full name matched part by part.
    out = re.sub(rf"(?:{re.escape(replacement)}\s+)+{re.escape(replacement)}", replacement, out)
    return out
