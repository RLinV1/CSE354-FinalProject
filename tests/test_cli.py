import json
from pathlib import Path

import pytest

from ats_analyzer.cli import main

SAMPLES = Path(__file__).parent.parent / "samples"


def test_missing_file_exits_nonzero_naming_it(tmp_path, capsys):
    missing = tmp_path / "nope.txt"
    code = main(["analyze", str(missing), str(SAMPLES / "job.txt")])
    assert code != 0
    assert "nope.txt" in capsys.readouterr().err


def test_empty_file_exits_nonzero_naming_it(tmp_path, capsys):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n", encoding="utf-8")
    code = main(["analyze", str(SAMPLES / "resume.txt"), str(empty)])
    assert code != 0
    assert "empty.txt" in capsys.readouterr().err


@pytest.mark.models
def test_analyze_writes_report_and_summary(tmp_path, capsys):
    out = tmp_path / "report.json"
    code = main(
        ["analyze", str(SAMPLES / "resume.txt"), str(SAMPLES / "job.txt"), "--out", str(out)]
    )
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert {"requirements", "missing_qualifications", "overall_score", "label"} <= set(report)
    assert 0 <= report["overall_score"] <= 100
    texts = [r["text"] for r in report["requirements"]]
    assert "Experience with AWS and Terraform" in texts
    assert "terraform" in report["missing_qualifications"]
    printed = capsys.readouterr().out
    assert report["label"] in printed
    assert "Missing" in printed


def test_unknown_experiment_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["experiment", "bogus"])
    assert exc.value.code == 2
    assert "bogus" in capsys.readouterr().err


def test_experiment_command_runs_named_experiment(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "ats_analyzer.experiments.run",
        lambda name, out_dir, skip_training: calls.append((name, out_dir, skip_training)) or {},
    )
    assert main(["experiment", "tfidf_both", "--out-dir", str(tmp_path)]) == 0
    assert main(["train", "--skip-training", "--out-dir", str(tmp_path)]) == 0
    assert calls == [
        ("tfidf_both", tmp_path, False),
        ("finetune_modernbert_nli", tmp_path, True),
    ]


def summary_report(trained_fit):
    return {
        "overall_score": 55.0,
        "label": "Potential Fit",
        "counts": {"covered": 1, "partial": 1, "missing": 0},
        "missing_qualifications": [],
        "trained_fit": trained_fit,
    }


def test_summary_prints_trained_prediction():
    from ats_analyzer.cli import summary

    fit = {
        "label": "Good Fit",
        "probabilities": {"No Fit": 0.1, "Potential Fit": 0.2, "Good Fit": 0.7},
        "model": "org/base-model",
    }
    text = summary(summary_report(fit))
    assert "Trained classifier: Good Fit (70%, org/base-model)" in text


def test_summary_without_trained_prediction():
    from ats_analyzer.cli import summary

    assert "Trained" not in summary(summary_report(None))


def test_serve_runs_uvicorn_on_localhost(monkeypatch):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: calls.append((app, kw)))
    assert main(["serve"]) == 0
    assert main(["serve", "--host", "0.0.0.0", "--port", "9000"]) == 0
    assert calls == [
        ("ats_analyzer.api:app", {"host": "127.0.0.1", "port": 8000}),
        ("ats_analyzer.api:app", {"host": "0.0.0.0", "port": 9000}),
    ]


def test_gold_candidates_command_builds_the_labeling_file(monkeypatch, tmp_path):
    import pandas as pd

    calls = {}
    test = pd.DataFrame(
        {"resume": list("abcdef"), "job": list("uvwxyz"), "label": [0, 1, 2, 1, 2, 0]},
        index=[10, 11, 12, 13, 14, 15],
    )
    monkeypatch.setattr("ats_analyzer.data.load_fit_pairs", lambda split, **kw: test)

    def compute(pairs, cache, variants=None, **kw):
        calls["compute"] = (list(pairs.index), cache, variants)
        return ["raw-a"]

    def build(raws, path, target, seed, pair_ids):
        calls["build"] = (raws, path, target, seed, pair_ids)
        return 7

    monkeypatch.setattr("ats_analyzer.evaluate.compute_raws", compute)
    monkeypatch.setattr("ats_analyzer.evaluate.build_gold_candidates", build)
    code = main(["gold-candidates", "--pairs", "3", "--target", "9", "--out-dir", str(tmp_path)])
    assert code == 0
    index, cache, variants = calls["compute"]
    assert len(index) == 3 and set(index) <= {11, 12, 13, 14}
    assert cache.parent.parent == tmp_path / "cache" and cache.name == "gold_3.pkl"
    assert variants == ("raw",)
    raws, path, target, seed, pair_ids = calls["build"]
    assert (raws, target, seed, pair_ids) == (["raw-a"], 9, 0, index)
    assert path.name == "gold_requirements_to_label.csv"


def test_gold_candidates_defaults_and_evaluate_leaves_the_file_alone():
    import inspect

    from ats_analyzer import evaluate
    from ats_analyzer.cli import main as cli_main

    assert "write_gold_template" not in inspect.getsource(evaluate)
    assert "build_gold_candidates" not in inspect.getsource(evaluate.run)
    with pytest.raises(SystemExit):
        cli_main(["gold-candidates", "--pairs", "x"])
