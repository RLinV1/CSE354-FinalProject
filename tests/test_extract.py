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
