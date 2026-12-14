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


# Skills common enough in job descriptions that a plain whole-word match is trustworthy. Used only to
# fill gaps in the NER output for a job's required skills.
WELL_KNOWN_SKILLS = (
    "SQL", "Python", "R", "Excel", "Power BI", "Tableau", "Looker", "Pandas", "NumPy", "Spark", "PySpark",
    "Snowflake", "Airflow", "AWS", "Azure", "Google Cloud", "Docker", "Kubernetes", "Git", "Linux", "Java",
    "JavaScript", "TypeScript", "React", "Node.js", "MongoDB", "PostgreSQL", "MySQL", "TensorFlow", "PyTorch",
    "scikit-learn", "SAS", "SPSS", "Machine Learning", "Deep Learning", "Statistics",
)


def job_skills(title: str, description: str, ner_skills: list[str]) -> list[str]:
    """A job's required skills: the model's SKILL entities, without words from the job title
    ("Analyst" in "Data Analyst" is a role, not a skill), plus well-known skills it missed."""
    title_words = {normalize_skill(w) for w in re.findall(r"[\w.+#-]+", title)}
    out: list[str] = []
    seen: set[str] = set()
    for skill in list(ner_skills) + [s for s in WELL_KNOWN_SKILLS if skill_in_text(s, description)]:
        skill = skill.strip()
        key = normalize_skill(skill)
        if key and key not in seen and key not in title_words:
            seen.add(key)
            out.append(skill)
    return out

