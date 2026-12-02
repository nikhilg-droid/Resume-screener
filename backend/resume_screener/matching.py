"""Match score: which of a job's required skills a candidate has. Pure Python, no model."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Different spellings of the same skill. Keys and values are already normalised.
ALIASES = {
    "js": "javascript",
    "ts": "typescript",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "postgres": "postgresql",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "powerbi": "power bi",
    "sklearn": "scikit-learn",
    "k8s": "kubernetes",
    "gcp": "google cloud",
    "amazon web services": "aws",
    "golang": "go",
    "vuejs": "vue",
    "vue.js": "vue",
    "angularjs": "angular",
    "nextjs": "next.js",
    "expressjs": "express",
    "express.js": "express",
    "mongo": "mongodb",
    "tf": "tensorflow",
    "py": "python",
    "python3": "python",
    "ms sql": "sql server",
    "mssql": "sql server",
    "azure cloud": "azure",
    "microsoft azure": "azure",
    "google cloud platform": "google cloud",
    "tailwindcss": "tailwind",
}

# Same skill written with or without spaces, dots and hyphens: "React JS", "react-js",
# "Scikit Learn", "PowerBI". Keys are the canonical name with those characters removed.
_CANONICAL = (
    "react", "node.js", "next.js", "vue", "express", "scikit-learn", "power bi", "machine learning",
    "deep learning", "natural language processing", "google cloud", "sql server", "github actions",
    "tailwind", "pyspark", "tensorflow", "pytorch", "javascript", "typescript",
)
_COMPACT = {re.sub(r"[\s.\-]", "", c): c for c in _CANONICAL}


def _compact(s: str) -> str:
    return re.sub(r"[\s.\-]", "", s)


def normalize_skill(skill: str) -> str:
    """Map spelling variants (ReactJS, React.js, react) to one canonical skill."""
    s = re.sub(r"\s+", " ", skill.strip().lower())
    s = s.rstrip(".,;:")  # trailing punctuation only, so "c++" and "c#" survive
    if s in ALIASES:
        return ALIASES[s]
    compact = _compact(s)
    if compact in _COMPACT:
        return _COMPACT[compact]
    if compact.endswith("js") and compact[:-2] in _COMPACT:  # "React JS"
        return _COMPACT[compact[:-2]]
    return ALIASES.get(compact, s)


def is_known_variant(skill: str) -> bool:
    """True when the skill hits the alias table, i.e. normalisation changed more than case."""
    s = re.sub(r"\s+", " ", skill.strip().lower()).rstrip(".,;:")
    return normalize_skill(skill) != s or s in _CANONICAL or s in ALIASES.values()


@dataclass
class SkillMatch:
    score: int  # 0-100
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def match_skills(required: list[str], candidate_skills: list[str]) -> SkillMatch:
    have = {normalize_skill(s) for s in candidate_skills}
    seen: set[str] = set()
    matched: list[str] = []
    missing: list[str] = []
    for skill in required:
        key = normalize_skill(skill)
        if not key or key in seen:
            continue
        seen.add(key)
        (matched if key in have else missing).append(skill)
    total = len(matched) + len(missing)
    score = round(100 * len(matched) / total) if total else 0
    return SkillMatch(score, matched, missing)


def parse_years(phrase: str) -> float | None:
    """'5+ years' -> 5, '2.5 yrs' -> 2.5. Words like 'eighteen' are not parsed."""
    m = re.search(r"\d+(?:\.\d+)?", phrase)
    if not m:
        return None
    value = float(m.group())
    return int(value) if value.is_integer() else value


MUST_WEIGHT = 2
NICE_WEIGHT = 1


@dataclass
class WeightedMatch:
    score: int  # 0-100
    matched_must: list[str] = field(default_factory=list)
    missing_must: list[str] = field(default_factory=list)
    matched_nice: list[str] = field(default_factory=list)
    missing_nice: list[str] = field(default_factory=list)


def weighted_match(must_have: list[str], nice_to_have: list[str], candidate_skills: list[str]) -> WeightedMatch:
    """Recruiter-weighted score: each must-have skill counts twice, each nice-to-have once."""
    must = match_skills(must_have, candidate_skills)
    must_keys = {normalize_skill(s) for s in must_have}
    nice = match_skills([s for s in nice_to_have if normalize_skill(s) not in must_keys], candidate_skills)
    total = MUST_WEIGHT * (len(must.matched) + len(must.missing)) + NICE_WEIGHT * (len(nice.matched) + len(nice.missing))
    got = MUST_WEIGHT * len(must.matched) + NICE_WEIGHT * len(nice.matched)
    score = round(100 * got / total) if total else 0
    return WeightedMatch(score, must.matched, must.missing, nice.matched, nice.missing)
