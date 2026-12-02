from resume_screener.privacy import candidate_ref, guess_name, scrub_pii


def test_masks_emails_and_phone_numbers():
    text = "Contact: ravi.sharma@example.com, +91-9876543210 or (022) 2345 6789."
    out = scrub_pii(text)
    assert "example.com" not in out and "9876543210" not in out and "2345 6789" not in out
    assert "[EMAIL]" in out and out.count("[PHONE]") == 2


def test_keeps_years_and_date_ranges():
    text = "Infosys 2015-2019, 3 years of Python; B.Tech 2014"
    assert scrub_pii(text) == text


def test_masks_street_addresses_and_pin_codes():
    out = scrub_pii("Lives at 221B Baker Street, London.\nAddress: Flat 4, Lake View, Pune 411001\nSkills: SQL")
    assert "Baker" not in out and "Lake View" not in out and "411001" not in out
    assert out.count("[ADDRESS]") == 2
    assert out.endswith("Skills: SQL")


def test_masks_indian_style_road_address():
    out = scrub_pii("12/3 MG Road, Bengaluru 560001")
    assert "MG Road" not in out and "560001" not in out


def test_replaces_name_from_header_line_with_candidate_id():
    text = "RAVI SHARMA\nData Analyst\nRavi led a team at Infosys."
    out = scrub_pii(text, candidate_ref="C7")
    assert "RAVI" not in out.upper().replace("CANDIDATE", "")
    assert out.startswith("Candidate C7")
    assert "Infosys" in out


def test_replaces_explicit_names_and_name_lines():
    out = scrub_pii("Name: Asha Rao\nAsha Rao worked at TCS.", candidate_ref="C2", names=["Asha Rao"])
    assert "Asha" not in out
    assert "TCS" in out


def test_masks_profile_links():
    out = scrub_pii("github.com/ravi-dev and https://www.linkedin.com/in/ravi-sharma-01")
    assert "ravi" not in out.lower()


def test_guess_name_ignores_headings_and_sentences():
    assert guess_name("RAVI SHARMA\nSkills") == "RAVI SHARMA"
    assert guess_name("CURRICULUM VITAE\nRavi") is None
    assert guess_name("Professional Summary\nx") is None
    assert guess_name("Python developer with 5 years of experience\n") is None
    assert guess_name("Name: Meera K. Iyer\nSkills") == "Meera K. Iyer"


def test_candidate_ref():
    assert candidate_ref(12) == "C12"
