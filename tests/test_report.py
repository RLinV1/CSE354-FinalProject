import pytest

from ats_analyzer.report import (
    Config,
    fit_label,
    missing_qualifications,
    overall_score,
    requirement_status,
)
from ats_analyzer.verify import Verdict

CFG = Config()


def test_supported_is_covered():
    assert requirement_status(Verdict("supported", 1, 0.9, 0.0), 0.2, False, CFG) == "covered"


def test_similar_but_unproven_is_partial():
    assert requirement_status(Verdict("unsupported", 1, 0.2, 0.1), 0.95, False, CFG) == "partial"


def test_keyword_hit_is_partial():
    assert requirement_status(Verdict("unsupported", 1, 0.2, 0.1), 0.01, True, CFG) == "partial"


def test_nothing_is_missing():
    assert (
        requirement_status(Verdict("unsupported", None, None, None), None, False, CFG) == "missing"
    )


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
    cfg = Config(support_threshold=0.6, label_thresholds=(35.0, 65.0))
    cfg.save(path)
    assert Config.load(path) == cfg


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
    p = {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}
    q = {"entailment": 0.02, "neutral": 0.9, "contradiction": 0.08}
    probs = {"template": [[p, q], [q, q]]}
    return Raw(reqs, units, job_ents, res_ents, cands, probs, 0.42)


def test_build_report_statuses_and_evidence():
    from ats_analyzer.report import build_report

    report = build_report(make_raw(), CFG)
    first, second = report["requirements"]
    assert first["status"] == "covered"
    assert first["evidence"] == "Wrote Python services for five years"
    assert set(first["scores"]) >= {"bi", "cross", "cross_prob", "entailment", "contradiction"}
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
    assert stages["nli_coverage"] == 0.5
    assert 0 < stages["cross_requirements"] < 1


def test_build_report_is_json_serializable():
    import json

    from ats_analyzer.report import build_report

    json.dumps(build_report(make_raw(), CFG))


def test_build_report_with_unknown_form_fails():
    from dataclasses import replace

    from ats_analyzer.report import build_report

    with pytest.raises(ValueError):
        build_report(make_raw(), replace(CFG, hypothesis_form="raw"))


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


def test_config_defaults_cover_every_shipped_key():
    import json
    from dataclasses import fields

    from ats_analyzer.report import CONFIG_PATH

    shipped = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert set(shipped) == {f.name for f in fields(Config)}
    assert shipped["premise_window"] in (0, 1)
    assert Config.load(CONFIG_PATH).premise_window == shipped["premise_window"]


def test_config_round_trips_premise_window(tmp_path):
    cfg = Config(hypothesis_form="raw", premise_window=1)
    cfg.save(tmp_path / "config.json")
    assert Config.load(tmp_path / "config.json") == cfg


def test_build_report_reads_the_variant_the_config_names():
    from dataclasses import replace

    from ats_analyzer.report import build_report

    raw = make_raw()
    weak = {"entailment": 0.01, "neutral": 0.9, "contradiction": 0.09}
    raw.probs = {"template": raw.probs["template"], "raw+w1": [[weak, weak], [weak, weak]]}
    assert build_report(raw, CFG)["counts"]["covered"] == 1
    windowed = replace(CFG, hypothesis_form="raw", premise_window=1)
    assert build_report(raw, windowed)["counts"]["covered"] == 0


def test_build_report_names_missing_variant():
    from dataclasses import replace

    from ats_analyzer.report import build_report

    with pytest.raises(ValueError, match=r"raw\+w1"):
        build_report(make_raw(), replace(CFG, hypothesis_form="raw", premise_window=1))


def test_premise_window_joins_neighbours_in_the_same_section():
    from ats_analyzer.extract import Unit
    from ats_analyzer.report import premise_text

    units = [
        Unit("Summary line", 0, "summary"),
        Unit("Data Engineer, Acme", 1, "experience"),
        Unit("Built pipelines in Python", 2, "experience"),
        Unit("Deployed on AWS", 3, "experience"),
        Unit("BS in Computer Science", 4, "education"),
    ]
    assert premise_text(units, 2, 0) == "Built pipelines in Python"
    assert premise_text(units, 2, 1) == (
        "Data Engineer, Acme Built pipelines in Python Deployed on AWS"
    )
    assert premise_text(units, 1, 1) == "Data Engineer, Acme Built pipelines in Python"
    assert premise_text(units, 3, 1) == "Built pipelines in Python Deployed on AWS"
    assert premise_text(units, 0, 1) == "Summary line"
    assert premise_text(units, 4, 5) == "BS in Computer Science"


class FakeBi:
    def encode(self, texts, **kwargs):
        import torch

        return torch.ones(len(texts), 3)


class FakeCross:
    def predict(self, pairs, **kwargs):
        import numpy as np

        return np.zeros(len(pairs))


class FakeNli:
    def __init__(self):
        self.model = type(
            "M",
            (),
            {
                "config": type(
                    "C", (), {"id2label": {0: "entailment", 1: "neutral", 2: "contradiction"}}
                )()
            },
        )()
        self.premises = []

    def predict(self, pairs, **kwargs):
        import numpy as np

        self.premises.append([premise for premise, _ in pairs])
        return np.tile([0.6, 0.3, 0.1], (len(pairs), 1))


def run_fake_models(variants):
    import spacy

    from ats_analyzer.data import build_skill_dictionary
    from ats_analyzer.report import run_models

    nli = FakeNli()
    models = type("Models", (), {"bi": FakeBi(), "cross": FakeCross(), "nli": nli})()
    resume = "Experience\nData Engineer, Acme\nBuilt pipelines in Python\nDeployed on AWS"
    raw = run_models(
        resume,
        "Requirements:\n- 3+ years of Python",
        models=models,
        nlp=spacy.blank("en"),
        skills=build_skill_dictionary([["python", "aws"]]),
        k=3,
        variants=variants,
    )
    return raw, nli


def test_run_models_computes_only_the_requested_variants():
    raw, nli = run_fake_models(("raw",))
    assert list(raw.probs) == ["raw"]
    assert len(nli.premises) == 1


def test_run_models_windowed_variant_widens_the_premise():
    raw, nli = run_fake_models(("raw", "raw+w1"))
    assert list(raw.probs) == ["raw", "raw+w1"]
    narrow, wide = nli.premises
    assert all(len(w) >= len(n) for n, w in zip(narrow, wide, strict=True))
    assert any(" " in w and w not in raw_texts(raw) for w in wide)
    assert [u.text for u in raw.units] == [
        "Data Engineer, Acme",
        "Built pipelines in Python",
        "Deployed on AWS",
    ]


def raw_texts(raw):
    return {u.text for u in raw.units}


def test_analyze_computes_only_the_variant_the_config_needs(monkeypatch):
    from dataclasses import replace

    from ats_analyzer import report

    seen = []
    monkeypatch.setattr(
        report, "run_models", lambda *a, **k: seen.append(k["variants"]) or make_raw()
    )
    monkeypatch.setattr("ats_analyzer.train.load_classifier", lambda path=None: None)
    report.analyze("r", "j", models=None, nlp=None, skills={}, cfg=CFG)
    assert seen == [("template",)]
    with pytest.raises(ValueError):
        report.analyze(
            "r", "j", models=None, nlp=None, skills={}, cfg=replace(CFG, hypothesis_form="bad")
        )
