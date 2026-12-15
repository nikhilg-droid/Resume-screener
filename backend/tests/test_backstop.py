"""Dictionary backstop: a required skill written in the resume counts even when the NER model misses it."""
import pytest

from resume_screener.profiles import skill_in_text


@pytest.mark.parametrize("skill,text,found", [
    ("SQL", "Wrote SQL queries daily.", True),
    ("SQL", "Strong in sql and Excel", True),
    ("SQL", "Used MySQLWorkbench", False),           # only whole words
    ("Power BI", "Dashboards in PowerBI.", True),    # spelling variants of the skill
    ("React", "Built apps with React.js", True),
    ("Node.js", "APIs in Node.js, then AWS", True),
    ("C++", "Embedded work in C++.", True),
    ("Excel modelling", "Advanced Excel modelling for budgets", True),
    ("Go", "Ready to go the extra mile", False),     # short skills must match the exact case
    ("Go", "Services written in Go and Rust", True),
    ("R", "Statistics in R and Python", True),
    ("R", "r", False),
])
def test_skill_in_text(skill, text, found):
    assert skill_in_text(skill, text) is found


def test_required_skill_in_resume_counts_even_when_ner_misses_it(agent_env):
    client = agent_env["client"]
    job = client.post("/api/jobs", json={"title": "Analyst", "description": "Python and Tableau.",
                                         "required_skills": ["Python", "Tableau"]}).json()
    # The fake tagger knows Python but not Tableau, like the real model missing SQL.
    c = client.post(f"/api/jobs/{job['id']}/candidates",
                    json={"resume_text": "Python developer. Tableau dashboards.", "label": "R1"}).json()
    row = client.get(f"/api/jobs/{job['id']}/candidates").json()[0]
    assert row["match"]["score"] == 100 and row["match"]["missing"] == []
    assert row["skills_from_text"] == ["Tableau"]
    assert "Tableau" in client.get(f"/api/candidates/{c['id']}").json()["entity_groups"]["SKILL"]
