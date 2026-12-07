import pytest

from ats_analyzer.data import (
    ALIASES,
    LABELS,
    build_skill_dictionary,
    load_fit_pairs,
    load_matching,
    parse_skill_list,
)


def test_parse_skill_list_reads_json_and_bad_rows():
    assert parse_skill_list('["Python", " SQL "]') == ["python", "sql"]
    assert parse_skill_list("not json") == []
    assert parse_skill_list(None) == []


def test_skill_dictionary_normalizes_aliases():
    skills = build_skill_dictionary([["JavaScript", "Python"], ["python", "docker"]])
    assert skills["js"] == "javascript"
    assert skills["javascript"] == "javascript"
    assert skills["python"] == "python"


def test_skill_dictionary_drops_generic_and_short_words():
    skills = build_skill_dictionary([["the", "a", "x", "and", "kubernetes"]])
    assert "the" not in skills
    assert "and" not in skills
    assert "x" not in skills
    assert skills["kubernetes"] == "kubernetes"


def test_skill_dictionary_drops_generic_business_words():
    skills = build_skill_dictionary(
        [["client", "innovation", "business", "skills", "software", "python"]]
    )
    assert set(skills) & {"client", "innovation", "business", "skills", "software"} == set()
    assert skills["python"] == "python"


def test_parse_skill_list_strips_trailing_punctuation():
    assert parse_skill_list('["scikit-learn.", "sql,"]') == ["scikit-learn", "sql"]


def test_label_mapping_is_ordinal():
    assert LABELS == {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}


@pytest.mark.data
def test_primary_test_split_size_and_labels():
    pairs = load_fit_pairs("test")
    assert len(pairs) == 1759
    assert set(pairs["label"]) <= {0, 1, 2}
    assert {"resume", "job"} <= set(pairs.columns)


@pytest.mark.data
def test_primary_sample_is_fixed_by_seed():
    a = load_fit_pairs("test", sample=200, seed=7)
    b = load_fit_pairs("test", sample=200, seed=7)
    assert len(a) == 200
    assert list(a.index) == list(b.index)


@pytest.mark.data
def test_secondary_files_have_columns_and_join():
    cv, job, matches = load_matching()
    assert {"candidate_id", "resume_text", "clean_skills"} <= set(cv.columns)
    assert {"job_id", "job_description", "clean_skills"} <= set(job.columns)
    assert {"candidate_id", "job_id", "final_score"} <= set(matches.columns)
    assert matches["candidate_id"].isin(cv["candidate_id"]).all()
    assert matches["job_id"].isin(job["job_id"]).all()


def test_skill_dictionary_skips_words_that_are_never_skills_alone():
    skills = build_skill_dictionary(
        [["Support", "solutions", "Analyst", "accountable for", "payroll"]]
    )
    assert set(skills) - set(ALIASES) - set(ALIASES.values()) == {"payroll"}
