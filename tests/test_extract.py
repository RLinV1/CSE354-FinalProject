import pytest

from ats_analyzer.data import build_skill_dictionary
from ats_analyzer.extract import (
    extract_entities,
    keyword_overlap,
    segment_job,
    segment_resume,
)

SKILLS = build_skill_dictionary(
    [["python", "sql", "aws", "docker", "spark", "javascript", "terraform", "kubernetes"]]
)

JOB = """About Us
We are a leading provider of delightful products for families around the world.

Requirements:
- 3+ years of Python development
- Strong SQL skills
- Experience with AWS and Docker
- Bachelor's degree in Computer Science
- Excellent written communication

Acme is an equal opportunity employer. All qualified applicants will receive consideration
regardless of race, color, religion, sex, or national origin.
"""


def texts(units):
    return [u.text for u in units]


def test_job_bullets_become_requirements():
    reqs = texts(segment_job(JOB, SKILLS))
    for line in [
        "3+ years of Python development",
        "Strong SQL skills",
        "Experience with AWS and Docker",
        "Bachelor's degree in Computer Science",
    ]:
        assert line in reqs


def test_job_boilerplate_is_dropped():
    reqs = " ".join(texts(segment_job(JOB, SKILLS))).lower()
    assert "equal opportunity" not in reqs
    assert "leading provider" not in reqs


def test_job_run_together_sentences_split():
    reqs = texts(segment_job("Strong communication skills.Experience with SQL required.", SKILLS))
    assert "Experience with SQL required." in reqs
    assert all("skills.Experience" not in r for r in reqs)


def test_long_company_prose_with_a_skill_is_not_a_requirement():
    blurb = (
        "Our platform team builds Python tools that power the world's most loved retailers "
        "and brands every single day."
    )
    assert segment_job(blurb, SKILLS) == []


def test_job_title_line_is_not_a_requirement():
    reqs = texts(segment_job("Senior Python Engineer\nRequirements:\n- 5+ years of Python", SKILLS))
    assert reqs == ["5+ years of Python"]


def test_company_voice_without_cue_is_not_a_requirement():
    assert segment_job("We build Python software for small shops.", SKILLS) == []
    assert texts(segment_job("We need someone with Python experience.", SKILLS)) == [
        "We need someone with Python experience."
    ]


def test_short_skill_line_is_a_requirement():
    assert texts(segment_job("Python, SQL, Docker", SKILLS)) == ["Python, SQL, Docker"]


def test_glued_job_heading_is_split():
    reqs = texts(segment_job("QualificationsBachelor's degree in Finance", SKILLS))
    assert reqs == ["Bachelor's degree in Finance"]


def test_requirement_units_keep_position():
    units = segment_job(JOB, SKILLS)
    assert [u.index for u in units] == sorted(u.index for u in units)


RESUME = """Summary
Backend engineer.
Experience
- Built ETL pipelines in Python and Apache Spark
- Deployed services on Kubernetes clusters
- Led migration of reporting to SQL Server
Education
BS in Computer Science, State University
"""


def test_resume_experience_bullets_tagged():
    units = segment_resume(RESUME)
    exp = [u for u in units if u.section == "experience"]
    assert texts(exp) == [
        "Built ETL pipelines in Python and Apache Spark",
        "Deployed services on Kubernetes clusters",
        "Led migration of reporting to SQL Server",
    ]


def test_resume_without_headings_is_other():
    units = segment_resume("Wrote code in Python. Shipped features weekly.")
    assert units
    assert {u.section for u in units} == {"other"}


def test_resume_glued_headings_split():
    units = segment_resume(
        "SummaryHighly motivated analyst.ExperienceAccountant at Acme, 2014-2015."
    )
    sections = {u.section for u in units}
    assert {"summary", "experience"} <= sections


@pytest.fixture(scope="module")
def nlp():
    from ats_analyzer.extract import load_nlp

    return load_nlp()


def norms(entities, kind):
    return {e.norm for e in entities if e.type == kind}


def test_known_technology_extracted(nlp):
    units = segment_resume("Built ETL pipelines in Python and Apache Spark")
    ents = extract_entities(units, SKILLS, nlp)
    assert {"python", "apache spark"} <= norms(ents, "skill")


def test_surface_variants_normalize(nlp):
    a = extract_entities(segment_resume("Wrote JS for the frontend"), SKILLS, nlp)
    b = extract_entities(segment_resume("Wrote JavaScript for the frontend"), SKILLS, nlp)
    assert norms(a, "skill") == norms(b, "skill") == {"javascript"}


def test_degree_and_years_extracted(nlp):
    units = segment_job("BS in Computer Science and 5+ years of backend experience", SKILLS)
    ents = extract_entities(units, SKILLS, nlp)
    degrees = [e for e in ents if e.type == "degree"]
    years = [e for e in ents if e.type == "experience_years"]
    assert degrees and "computer science" in degrees[0].norm
    assert [e.value for e in years] == [5]


def test_entities_record_their_unit(nlp):
    units = segment_resume(RESUME)
    ents = extract_entities(units, SKILLS, nlp)
    k8s = next(e for e in ents if e.norm == "kubernetes")
    assert "Kubernetes" in units[k8s.unit].text


def test_keyword_overlap_partial():
    result = keyword_overlap({"python", "sql", "aws", "docker"}, {"python", "sql", "java"})
    assert result.score == 0.5
    assert result.missing == {"aws", "docker"}
    assert result.found == {"python", "sql"}


def test_keyword_overlap_undefined_without_job_skills():
    assert keyword_overlap(set(), {"python"}).score is None


def test_license_line_is_a_requirement():
    assert texts(segment_job("Requirements:\n- Active Registered Nurse license", SKILLS)) == [
        "Active Registered Nurse license"
    ]


def test_glued_heading_with_colon_keeps_the_requirement_text():
    reqs = texts(
        segment_job("Requirements:Demonstrate strong mechanical aptitude and Python skills", SKILLS)
    )
    assert reqs == ["Demonstrate strong mechanical aptitude and Python skills"]


def test_labelled_line_keeps_the_text_after_the_colon():
    reqs = texts(segment_job("Key Skills: Angular 10, Python and SQL", SKILLS))
    assert reqs == ["Angular 10, Python and SQL"]


def test_labelled_heading_after_a_sentence_is_split():
    reqs = texts(segment_job("Strong SQL skills.Requirements:Experience with Docker", SKILLS))
    assert reqs == ["Strong SQL skills.", "Experience with Docker"]


def test_labelled_resume_line_sets_its_section():
    units = segment_resume("Key Skills: Python, SQL\nExperience: Built ETL pipelines")
    assert [(u.section, u.text) for u in units] == [
        ("skills", "Python, SQL"),
        ("experience", "Built ETL pipelines"),
    ]


def test_lowercase_text_after_a_label_does_not_join_the_heading():
    units = segment_resume("Skills: python, sql")
    assert [(u.section, u.text) for u in units] == [("skills", "python, sql")]


def test_heading_only_resume_units_are_dropped():
    units = segment_resume("Skill\nSkills:\nSummary\nExperience\nCertification\nPython")
    assert texts(units) == ["Python"]


def test_single_real_skill_is_kept():
    assert texts(segment_resume("Skills\nPython")) == ["Python"]


def test_job_history_blob_splits_at_each_date_range():
    ranges = ["02/2008to04/2012", "05/2005 to 04/2008", "01/2003-Current", "2015 - Present"]
    blob = "Analyst " + " ".join(f"{r} Acme Corp {'worked on reports ' * 6}" for r in ranges)
    units = texts(segment_resume(blob))
    assert len(units) == 5
    for unit, date in zip(units[1:], ranges, strict=True):
        assert unit.startswith(date)


def test_short_lines_keep_their_dates():
    assert texts(segment_resume("Accountant at Acme 2014 - Present")) == [
        "Accountant at Acme 2014 - Present"
    ]


def test_glued_sentences_in_a_long_unit_are_split():
    long_unit = (
        " ".join(["maintained"] * 70) + " databases for departmental useIdentified system issues"
    )
    units = texts(segment_resume(long_unit))
    assert len(units) == 2
    assert units[0].endswith("departmental use")
    assert units[1] == "Identified system issues"


def test_camel_case_words_survive_in_normal_lines():
    assert texts(segment_resume("Skills\nJavaScript, PowerBI, TypeScript")) == [
        "JavaScript, PowerBI, TypeScript"
    ]


def test_marketing_sentence_with_a_weak_cue_is_not_a_requirement():
    text = (
        "Personal development and becoming the best you is all about growth and exploring new "
        "skills and opportunities  both in and out of the office."
    )
    assert segment_job(text, SKILLS) == []


def test_company_voice_needs_a_strong_cue():
    assert texts(segment_job("You must have 3+ years of experience with Python.", SKILLS)) == [
        "You must have 3+ years of experience with Python."
    ]
    assert segment_job("Join us and grow your skills with Python.", SKILLS) == []
    assert segment_job("We value strong teamwork and our Python skills culture.", SKILLS) == []
    assert texts(segment_job("Our ideal candidate has a Bachelor's degree.", SKILLS)) == [
        "Our ideal candidate has a Bachelor's degree."
    ]
    assert texts(segment_job("You will need Python proficiency.", SKILLS)) == [
        "You will need Python proficiency."
    ]


NOT_REQUIREMENTS = [
    "Education And Experience",
    "Key Supervisory Responsibilities",
    "Knowledge, Skills And Abilities",
    "Required Qualifications, Capabilities, And Skills",
    "Preferred Qualifications, Capabilities, And Skills",
    "Desired Skills & Experience",
    "Required Experience & Skills",
    "Required Skills & Experience",
    "Job Requirement",
    "Type Of Hire",
    "Why AppFolio",
    "Engr KnowledgeComprehensionIndustryGov StandardsInformation "
    "Technology FluencyResearch Methods",
    "Perform related and unrelated duties as required.",
    "Employees are expected to follow the Firm's current COVID-19 or other infectious disease "
    "health and safety requirements, including local requirements.",
    "This role is also eligible for bonus, equity and benefits.",
    "Position Type: Full-Time, W2 Direct Hire. (",
]


@pytest.mark.parametrize("line", NOT_REQUIREMENTS)
def test_headings_and_non_qualifications_are_dropped(line):
    reqs = texts(segment_job(f"Requirements:\n{line}\n- 5+ years of Python", SKILLS))
    assert reqs == ["5+ years of Python"]


def test_degree_and_short_requirement_lines_are_not_headings():
    reqs = texts(segment_job("Bachelor of Computer Engineering\nFamiliarity with Linux.", SKILLS))
    assert reqs == ["Bachelor of Computer Engineering", "Familiarity with Linux."]


def test_long_job_blob_is_split_and_each_piece_judged():
    tools = ["Alpha", "Beta", "Gamma", "Delta", "Omega"] * 2
    blob = "".join(f"Experience with {t} systems and related tooling in production" for t in tools)
    blob += "Managing the plant capital budget"
    reqs = texts(segment_job(blob, SKILLS))
    assert len(reqs) == 10
    assert reqs[0] == "Experience with Alpha systems and related tooling in production"
    assert all(r.startswith("Experience with") for r in reqs)


def test_inline_label_in_a_long_line_is_split():
    filler = " ".join(["Join our friendly team"] * 10)
    text = f"{filler} What you'll do: Strong Python skills required"
    assert texts(segment_job(text, SKILLS)) == ["Strong Python skills required"]


def test_segment_job_keeps_short_capitalised_skill_line():
    reqs = segment_job("Python Experience\nDesired Skills & Experience\n", {"python": "python"})
    assert [r.text for r in reqs] == ["Python Experience"]
