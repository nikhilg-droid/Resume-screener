"""A candidate's details grouped by label, as the shortlist, the fit report and the agent tools
all read them. Everything here is computed from stored entities, never by an LLM."""
from __future__ import annotations

from .db import Candidate
from .matching import normalize_skill, parse_years
from .text import LABELS


def entity_groups(candidate: Candidate) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {label: [] for label in LABELS}
    for e in candidate.entities:
        values = groups.setdefault(e.label, [])
        if all(normalize_skill(v) != normalize_skill(e.text) for v in values):
            values.append(e.text)
    return groups


def years_experience(groups: dict[str, list[str]]) -> float | None:
    years = [y for y in (parse_years(p) for p in groups.get("YEARS_EXP", [])) if y is not None]
    return max(years) if years else None
