import pytest

from ats_analyzer.report import (
    Config,
    fit_label,
    missing_qualifications,
    overall_score,
    requirement_status,
)

CFG = Config(cover_threshold=0.8, partial_threshold=0.5)


def test_strong_relevance_is_covered():
    assert requirement_status(0.95, False, CFG) == "covered"


def test_middling_relevance_is_partial():
    assert requirement_status(0.6, False, CFG) == "partial"


def test_keyword_hit_is_partial():
    assert requirement_status(0.01, True, CFG) == "partial"


def test_nothing_is_missing():
    assert requirement_status(None, False, CFG) == "missing"
    assert requirement_status(0.2, False, CFG) == "missing"


def test_strong_resume_scores_100():
    score = overall_score(["covered", "covered"], 1.0, CFG)
    assert score == 100
    assert fit_label(score, CFG) == "Good Fit"


def test_empty_overlap_scores_0():
    score = overall_score(["missing", "missing"], 0.0, CFG)
    assert score == 0
    assert fit_label(score, CFG) == "No Fit"


def test_undefined_overlap_uses_coverage_only():
    assert overall_score(["covered", "partial"], None, CFG) == pytest.approx(75)


def test_no_requirements_and_no_skills_scores_0():
    assert overall_score([], None, CFG) == 0


def test_label_thresholds():
    cfg = Config(label_thresholds=(40.0, 70.0))
    assert fit_label(39.9, cfg) == "No Fit"
    assert fit_label(40.0, cfg) == "Potential Fit"
    assert fit_label(70.0, cfg) == "Good Fit"


def test_missing_qualifications_no_duplicates():
    reqs = [
        {"text": "Terraform", "status": "missing"},
        {"text": "Python", "status": "covered"},
        {"text": "Kafka streaming experience", "status": "missing"},
    ]
    result = missing_qualifications(reqs, {"terraform", "aws"})
    assert result == ["Terraform", "Kafka streaming experience", "aws"]


def test_config_round_trips(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(cover_threshold=0.7, label_thresholds=(35.0, 65.0))
    cfg.save(path)
    assert Config.load(path) == cfg


def test_config_ignores_old_evidence_checker_settings(tmp_path):
    import json

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"hypothesis_form": "raw", "support_threshold": 0.5, "partial_threshold": 0.3}),
        encoding="utf-8",
    )
    assert Config.load(path) == Config(partial_threshold=0.3)


def make_raw():
    from ats_analyzer.extract import Entity, Unit
    from ats_analyzer.match import Candidate
    from ats_analyzer.report import Raw

    reqs = [Unit("3+ years of Python", 0, "requirement"), Unit("Terraform", 1, "requirement")]
    units = [
        Unit("Wrote Python services for five years", 0, "experience"),
        Unit("Organized team lunches", 1, "other"),
    ]
    job_ents = [
        Entity("Python", "python", "skill", 0),
        Entity("Terraform", "terraform", "skill", 1),
    ]
    res_ents = [Entity("Python", "python", "skill", 0)]
    cands = [
        [Candidate(0, 0.7, 4.0), Candidate(1, 0.1, -9.0)],
        [Candidate(1, 0.05, -10.0), Candidate(0, 0.02, -11.0)],
    ]
    return Raw(reqs, units, job_ents, res_ents, cands, 0.42)


def test_build_report_statuses_and_evidence():
    from ats_analyzer.report import build_report

    report = build_report(make_raw(), CFG)
    first, second = report["requirements"]
    assert first["status"] == "covered"
    assert first["evidence"] == "Wrote Python services for five years"
    assert set(first["scores"]) == {"bi", "cross", "cross_prob"}
    assert "nli" not in first
    assert second["status"] == "missing"
    assert report["missing_qualifications"] == ["Terraform"]
    assert report["keyword_overlap"]["missing"] == ["terraform"]


def test_build_report_score_and_stage_scores():
    from ats_analyzer.report import build_report

    report = build_report(make_raw(), CFG)
    assert report["overall_score"] == pytest.approx(100 * (0.7 * 0.5 + 0.3 * 0.5))
    assert report["label"] == "Potential Fit"
    stages = report["stage_scores"]
    assert stages["keyword_overlap"] == 0.5
    assert stages["sbert_document"] == 0.42
    assert stages["sbert_requirements"] == pytest.approx((0.7 + 0.05) / 2)
    assert stages["strong_matches"] == 0.5
    assert "nli_coverage" not in stages
    assert 0 < stages["cross_requirements"] < 1


def test_build_report_is_json_serializable():
    import json

    from ats_analyzer.report import build_report

    json.dumps(build_report(make_raw(), CFG))


WEIGHTS = {
    "features": ["strong_matches"],
    "mean": [0.0],
    "scale": [1.0],
    "coef": [[-5.0], [0.0], [5.0]],
    "intercept": [0.0, 0.0, 0.0],
}


def test_learned_final_step_picks_label_and_score():
    from dataclasses import replace

    from ats_analyzer.report import build_report

    report = build_report(make_raw(), replace(CFG, final_weights=WEIGHTS))
    probs = report["final_probabilities"]
    assert sum(probs.values()) == pytest.approx(1)
    assert max(probs, key=probs.get) == report["label"] == "Good Fit"
    expected = 100 * (probs["Good Fit"] + 0.5 * probs["Potential Fit"])
    assert report["overall_score"] == pytest.approx(expected, abs=0.01)
    assert report["stage_scores"]["combined"] == pytest.approx(report["overall_score"] / 100)


def test_fixed_formula_without_learned_weights():
    from ats_analyzer.report import build_report

    report = build_report(make_raw(), CFG)
    assert report["final_probabilities"] is None


def test_config_with_learned_weights_round_trips(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(final_weights=WEIGHTS)
    cfg.save(path)
    assert Config.load(path) == cfg


def fake_classifier(monkeypatch, probs):
    import numpy as np

    calls = []
    monkeypatch.setattr("ats_analyzer.train.load_classifier", lambda path=None: ("model", "tok"))

    def predict(model, tok, resumes, jobs, max_length=512):
        calls.append((model, tok, list(resumes), list(jobs), max_length))
        return np.array([probs])

    monkeypatch.setattr("ats_analyzer.train.predict_probs", predict)
    return calls


def test_trained_fit_uses_saved_classifier(monkeypatch, tmp_path):
    import json

    from ats_analyzer.report import trained_fit

    (tmp_path / "training.json").write_text(
        json.dumps({"settings": {"base": "org/base-model", "max_length": 256}}), encoding="utf-8"
    )
    calls = fake_classifier(monkeypatch, [0.1, 0.2, 0.7])
    fit = trained_fit("my resume", "the job", tmp_path)
    assert fit == {
        "label": "Good Fit",
        "probabilities": {
            "No Fit": pytest.approx(0.1),
            "Potential Fit": pytest.approx(0.2),
            "Good Fit": pytest.approx(0.7),
        },
        "model": "org/base-model",
    }
    assert calls == [("model", "tok", ["my resume"], ["the job"], 256)]


def test_trained_fit_names_model_dir_without_training_record(monkeypatch, tmp_path):
    from ats_analyzer.report import trained_fit

    fake_classifier(monkeypatch, [0.6, 0.3, 0.1])
    fit = trained_fit("r", "j", tmp_path / "my-classifier")
    assert fit["label"] == "No Fit"
    assert fit["model"] == "my-classifier"


def test_trained_fit_is_none_without_classifier(monkeypatch, tmp_path):
    from ats_analyzer.report import trained_fit

    monkeypatch.setattr("ats_analyzer.train.load_classifier", lambda path=None: None)
    assert trained_fit("r", "j", tmp_path) is None


def test_analyze_adds_trained_fit_and_keeps_zero_shot_score(monkeypatch, tmp_path):
    import json

    from ats_analyzer import report

    monkeypatch.setattr(report, "run_models", lambda *a, **k: make_raw())
    fake_classifier(monkeypatch, [0.2, 0.5, 0.3])
    out = report.analyze(
        "r", "j", models=None, nlp=None, skills={}, cfg=CFG, classifier_dir=tmp_path
    )
    assert out["label"] == "Potential Fit"
    assert out["overall_score"] == report.build_report(make_raw(), CFG)["overall_score"]
    assert out["trained_fit"]["label"] == "Potential Fit"
    json.dumps(out)


def test_analyze_default_classifier_missing_gives_null(monkeypatch):
    from ats_analyzer import report

    monkeypatch.setattr(report, "run_models", lambda *a, **k: make_raw())
    seen = []
    monkeypatch.setattr(
        "ats_analyzer.train.load_classifier", lambda path=None: seen.append(path) or None
    )
    assert (
        report.analyze("r", "j", models=None, nlp=None, skills={}, cfg=CFG)["trained_fit"] is None
    )
    assert seen == [None]


def test_final_step_sees_resume_and_job_length():
    import math

    from ats_analyzer.report import build_report, pipeline_features

    raw = make_raw()
    raw.resume_words, raw.job_words = 99, 9
    report = build_report(raw, CFG)
    features = pipeline_features(report["stage_scores"], report["counts"], raw)
    assert features["requirements"] == 2
    assert features["resume_words"] == pytest.approx(math.log1p(99))
    assert features["job_words"] == pytest.approx(math.log1p(9))
