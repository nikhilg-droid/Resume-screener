"""A candidate's details grouped by label, as the shortlist, the fit report and the agent tools
all read them. Everything here is computed from stored entities and the resume text, never by an LLM."""
from __future__ import annotations

from .db import Candidate
from .matching import normalize_skill, parse_years, skill_in_text  # noqa: F401 (skill_in_text re-exported)
from .text import LABELS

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
