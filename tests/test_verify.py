from types import SimpleNamespace

import numpy as np
import pytest

from ats_analyzer.verify import Verdict, decide, hypothesis, nli_probs, variant_key, variant_parts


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


class FakeNli:
    def __init__(self, id2label, rows):
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=id2label))
        self.rows = rows

    def predict(self, pairs, **kwargs):
        return np.array(self.rows[: len(pairs)])


def test_three_label_models_keep_their_labels_lowercased():
    nli = FakeNli({0: "ENTAILMENT", 1: "Neutral", 2: "contradiction"}, [[0.7, 0.2, 0.1]])
    assert nli_probs([("a", "b")], nli) == [
        {"entailment": pytest.approx(0.7), "neutral": 0.2, "contradiction": 0.1}
    ]


def test_label_order_comes_from_the_model_config():
    nli = FakeNli({0: "contradiction", 1: "entailment", 2: "neutral"}, [[0.1, 0.7, 0.2]])
    assert nli_probs([("a", "b")], nli)[0]["entailment"] == pytest.approx(0.7)


def test_two_label_models_map_not_entailment_to_neutral():
    nli = FakeNli({0: "entailment", 1: "not_entailment"}, [[0.8, 0.2], [0.1, 0.9]])
    first, second = nli_probs([("a", "b"), ("c", "d")], nli)
    assert first == {"entailment": 0.8, "neutral": 0.2, "contradiction": 0.0}
    assert second["entailment"] == pytest.approx(0.1)
    assert decide([1, 2], [first, second]).label == "supported"


def test_model_without_entailment_label_is_an_error():
    nli = FakeNli({0: "LABEL_0", 1: "LABEL_1"}, [[0.5, 0.5]])
    with pytest.raises(ValueError, match="entailment"):
        nli_probs([("a", "b")], nli)


def test_no_pairs_needs_no_model():
    assert nli_probs([], None) == []


def test_variant_keys_name_form_and_window():
    assert variant_key("raw") == "raw"
    assert variant_key("template", 0) == "template"
    assert variant_key("raw", 1) == "raw+w1"
    assert variant_parts("raw+w1") == ("raw", 1)
    assert variant_parts("template") == ("template", 0)
    with pytest.raises(ValueError):
        variant_key("other")
    with pytest.raises(ValueError):
        variant_key("raw", -1)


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
