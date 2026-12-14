"""A candidate's details grouped by label, as the shortlist, the fit report and the agent tools
all read them. Everything here is computed from stored entities and the resume text, never by an LLM."""
from __future__ import annotations

import re

from .db import Candidate
from .matching import ALIASES, normalize_skill, parse_years
from .text import LABELS

_SEP = r"[\s.\-]?"


def _pattern(form: str) -> str:
    """'power bi' also matches 'PowerBI' and 'Power-BI'; 'node.js' also matches 'NodeJS'."""
    return _SEP.join(re.escape(part) for part in re.split(r"[\s.\-]+", form.strip()) if part)


def skill_in_text(skill: str, text: str) -> bool:
    """True when the skill, or a known spelling of it, appears as a whole word in the text.
    Skills of one or two letters (R, Go, C#) must match the case as written, so "go" the verb does not count."""
    canonical = normalize_skill(skill)
    if not canonical or not text:
        return False
    boundary = r"(?<![\w+#]){}(?![\w+#])"
    if len(re.sub(r"[\W_]", "", canonical)) <= 2:
        return re.search(boundary.format(re.escape(skill.strip())), text) is not None
    forms = {canonical, skill.strip().lower()} | {k for k, v in ALIASES.items() if v == canonical}
    return any(re.search(boundary.format(_pattern(f)), text, re.IGNORECASE) for f in forms if f)


def skills_from_text(candidate: Candidate) -> list[str]:
    """Required skills the NER model missed but the resume states in plain words (the dictionary backstop)."""
    found = {normalize_skill(e.text) for e in candidate.entities if e.label == "SKILL"}
    out: list[str] = []
    for skill in candidate.job.required_skills if candidate.job else []:
        key = normalize_skill(skill)
        if key and key not in found and skill_in_text(skill, candidate.resume_text or ""):
            found.add(key)
            out.append(skill)
    return out


def entity_groups(candidate: Candidate) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {label: [] for label in LABELS}
    for e in candidate.entities:
        values = groups.setdefault(e.label, [])
        if all(normalize_skill(v) != normalize_skill(e.text) for v in values):
            values.append(e.text)
    groups["SKILL"].extend(skills_from_text(candidate))
    return groups


def has_skill(candidate: Candidate, skill: str, groups: dict[str, list[str]] | None = None) -> bool:
    """For skills outside the job's required list (a recruiter's must-have): model entities, then the text."""
    groups = groups or entity_groups(candidate)
    key = normalize_skill(skill)
    return any(normalize_skill(s) == key for s in groups["SKILL"]) or skill_in_text(skill, candidate.resume_text or "")


def years_experience(groups: dict[str, list[str]]) -> float | None:
    years = [y for y in (parse_years(p) for p in groups.get("YEARS_EXP", [])) if y is not None]
    return max(years) if years else None
