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


def test_pay_benefits_eeo_and_company_lines_are_dropped():
    job = """Requirements:
- 3+ years of Python experience
- Knowledge of insurance accounting a plus
Pay Range: $81k - $102k, depending on experience.
Hourly rate of $60-95 per hour, varying based on skills and experience.
Medical, dental and vision insurance
Generous PTO and paid holidays
Flexible vacation policy and Python training
Extensive Medical, Dental, and Vision plans
Pet insurance and AWS credits
Tuition reimbursement and professional development budget
We are an Equal Employment Opportunity employer and value diverse skills.
If you are a qualified individual with a disability, you may request a reasonable accommodation.
We are a leading provider of cloud software with 20 years of experience.
When you join our team, you will grow your skills every day.
Interested candidates should send your resume with relevant experience.
"""
    assert texts(segment_job(job, SKILLS)) == [
        "3+ years of Python experience",
        "Knowledge of insurance accounting a plus",
    ]


def test_bonus_as_a_plus_is_kept():
    reqs = texts(segment_job("Knowledge of Docker is a bonus.", SKILLS))
    assert reqs == ["Knowledge of Docker is a bonus."]


@pytest.mark.parametrize(
    "glued, expected",
    [
        (
            "RequirementsBachelor's degree in Computer Science",
            ["Bachelor's degree in Computer Science"],
        ),
        ("QualificationsExperience with Python", ["Experience with Python"]),
        (
            "Strong communication skillsExperience with Python",
            ["Strong communication skills", "Experience with Python"],
        ),
        (
            "Responsibilities:Build data pipelines in Python",
            ["Build data pipelines in Python"],
        ),
        (
            "What you bring:Strong SQL skillsKnowledge of AWS",
            ["Strong SQL skills", "Knowledge of AWS"],
        ),
    ],
)
def test_glued_job_text_is_split(glued, expected):
    assert texts(segment_job(glued, SKILLS)) == expected


def test_line_ending_in_colon_keeps_earlier_sentences():
    reqs = texts(segment_job("Strong SQL skills. This role has the following demands:", SKILLS))
    assert reqs == ["Strong SQL skills."]


def test_long_sentence_ending_in_glued_heading_is_kept():
    line = "Strong understanding of SQL and process improvement methods in an Agile team Plusses:"
    assert texts(segment_job(line + "Docker", SKILLS))[0] == line


def test_run_together_after_acronym_is_split():
    reqs = texts(segment_job("Knowledge of balance of systems (BOS).Experience with SQL.", SKILLS))
    assert reqs == ["Knowledge of balance of systems (BOS).", "Experience with SQL."]


def test_camel_case_names_are_not_split():
    line = "Experience with JavaScript, GitHub, PowerPoint and macOS"
    assert texts(segment_job(line, SKILLS)) == [line]


@pytest.mark.parametrize(
    "line",
    [
        "Ph.D. in Physics required.",
        "M.S. or Ph.D. in Computer Science preferred.",
        "B.S. in Accounting required.",
        "Experience with cloud tools, e.g. AWS or GCP.",
        "Knowledge of scripting, i.e. Python and Bash.",
    ],
)
def test_abbreviations_are_not_split(line):
    assert texts(segment_job(line, SKILLS)) == [line]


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
