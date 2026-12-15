"""Required skills taken from a job description: NER output, minus title words, plus well-known skills it missed."""
from resume_screener.matching import job_skills


def test_title_words_are_not_skills():
    assert job_skills("Data Analyst", "We need an Analyst.", ["Analyst", "Python"]) == ["Python"]


def test_well_known_skills_in_the_description_are_added_when_ner_misses_them():
    desc = "Write SQL daily, analyse data in Python and build Power BI dashboards. Ready to go."
    assert job_skills("Data Analyst", desc, ["Python"]) == ["Python", "SQL", "Power BI"]


def test_ner_order_is_kept_and_duplicates_dropped():
    assert job_skills("Engineer", "Python, python and AWS", ["python", "Python", "AWS"]) == ["python", "AWS"]
