import pytest

from ats_analyzer.verify import Verdict, decide, hypothesis, nli_probs


def probs(e, n, c):
    return {"entailment": e, "neutral": n, "contradiction": c}


def test_hypothesis_forms():
    assert hypothesis("Python", "raw") == "Python"
    assert hypothesis("Python", "template") == "The candidate has experience with: Python"
    with pytest.raises(ValueError):
        hypothesis("Python", "other")


def test_best_of_several_candidates_supports():
    result = decide([3, 5, 8], [probs(0.2, 0.7, 0.1), probs(0.9, 0.05, 0.05), probs(0.1, 0.8, 0.1)])
    assert result == Verdict("supported", 5, 0.9, 0.05)


def test_no_candidates_unsupported():
    assert decide([], []) == Verdict("unsupported", None, None, None)


def test_contradicted_when_none_supported():
    result = decide([1, 2], [probs(0.1, 0.2, 0.7), probs(0.2, 0.7, 0.1)])
    assert result.label == "contradicted"
    assert result.unit == 1


def test_unsupported_reports_best_entailment_unit():
    result = decide([1, 2], [probs(0.1, 0.8, 0.1), probs(0.3, 0.6, 0.1)])
    assert result.label == "unsupported"
    assert result.unit == 2


@pytest.fixture(scope="module")
def nli():
    from ats_analyzer.match import load_models

    return load_models().nli


def top(p):
    return max(p, key=p.get)


@pytest.mark.models
def test_supporting_evidence(nli):
    p = nli_probs(
        [
            (
                "Wrote Python services in production from 2019 to 2024",
                "3+ years of Python development",
            )
        ],
        nli,
    )[0]
    assert top(p) == "entailment"


@pytest.mark.models
def test_similar_wording_without_evidence(nli):
    p = nli_probs(
        [("Interested in growing into a team lead role", "Experience leading a team")], nli
    )[0]
    assert top(p) != "entailment"


@pytest.mark.models
def test_contradicting_evidence(nli):
    p = nli_probs(
        [("Security clearance expired in 2018", "Must hold an active security clearance")], nli
    )[0]
    assert p["contradiction"] > p["entailment"]


@pytest.mark.models
def test_probabilities_sum_to_one(nli):
    p = nli_probs([("I know SQL", "SQL")], nli)[0]
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-4)
