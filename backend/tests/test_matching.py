from resume_screener.matching import match_skills, normalize_skill, parse_years


def test_normalize_ignores_case_spacing_and_trailing_punctuation():
    assert normalize_skill("  Python. ") == "python"
    assert normalize_skill("Machine   Learning") == "machine learning"


def test_normalize_maps_common_aliases():
    assert normalize_skill("JS") == normalize_skill("JavaScript")
    assert normalize_skill("ML") == normalize_skill("machine learning")
    assert normalize_skill("Postgres") == normalize_skill("PostgreSQL")
    assert normalize_skill("ReactJS") == normalize_skill("React")


def test_normalize_keeps_symbols_that_change_meaning():
    assert normalize_skill("C++") != normalize_skill("C")
    assert normalize_skill("C#") != normalize_skill("C")


def test_match_skills_scores_share_of_required_skills_found():
    m = match_skills(["Python", "SQL", "Docker", "AWS"], ["python", "Docker", "Excel"])
    assert m.score == 50
    assert m.matched == ["Python", "Docker"]
    assert m.missing == ["SQL", "AWS"]


def test_match_skills_counts_duplicate_required_skills_once():
    m = match_skills(["Python", "python", "SQL"], ["Python"])
    assert m.score == 50
    assert m.matched == ["Python"]


def test_match_skills_with_no_required_skills_is_zero():
    m = match_skills([], ["Python"])
    assert (m.score, m.matched, m.missing) == (0, [], [])


def test_parse_years_reads_numbers_in_experience_phrases():
    assert parse_years("3 years") == 3
    assert parse_years("5+ years of experience") == 5
    assert parse_years("2.5 yrs") == 2.5
    assert parse_years("eighteen months") is None


def test_normalize_maps_spelling_variants_to_one_canonical_skill():
    for variant in ["ReactJS", "React.js", "react", "React JS", "react-js"]:
        assert normalize_skill(variant) == "react", variant
    assert normalize_skill("NodeJS") == normalize_skill("Node.js")
    assert normalize_skill("Golang") == "go"
    assert normalize_skill("Scikit Learn") == "scikit-learn"
    assert normalize_skill("PowerBI") == normalize_skill("Power BI")


def test_is_known_skill_reports_alias_hits():
    from resume_screener.matching import is_known_variant
    assert is_known_variant("ReactJS")
    assert not is_known_variant("Underwater basket weaving")


def test_weighted_match_counts_must_haves_double():
    from resume_screener.matching import weighted_match
    m = weighted_match(["Python", "AWS"], ["Docker"], ["python", "docker"])
    # (2*1 + 1*1) / (2*2 + 1*1) = 3/5
    assert m.score == 60
    assert m.matched_must == ["Python"] and m.missing_must == ["AWS"]
    assert m.matched_nice == ["Docker"] and m.missing_nice == []


def test_weighted_match_ignores_nice_to_have_that_is_also_must_have():
    from resume_screener.matching import weighted_match
    m = weighted_match(["Python"], ["python", "SQL"], ["Python"])
    assert m.missing_nice == ["SQL"] and m.matched_nice == []
    assert m.score == 67


def test_weighted_match_with_no_weights_is_zero():
    from resume_screener.matching import weighted_match
    assert weighted_match([], [], ["Python"]).score == 0
