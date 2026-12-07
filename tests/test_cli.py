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
        lambda name, out_dir, skip_training, no_overlap: (
            calls.append((name, out_dir, skip_training, no_overlap)) or {}
        ),
    )
    assert main(["experiment", "tfidf_both", "--out-dir", str(tmp_path)]) == 0
    assert main(["train", "--skip-training", "--out-dir", str(tmp_path)]) == 0
    assert main(["experiment", "tfidf_both", "--no-overlap"]) == 0
    assert calls == [
        ("tfidf_both", tmp_path, False, False),
        ("finetune_deberta_large", tmp_path, True, False),
        ("tfidf_both", Path("results/no_overlap"), False, True),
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


def test_evaluate_can_use_the_fair_split(monkeypatch):
    calls = []
    monkeypatch.setattr("ats_analyzer.evaluate.run", lambda **kw: calls.append(kw) or {})
    assert main(["evaluate", "--tune", "--no-overlap"]) == 0
    assert calls[0]["no_overlap"] is True and calls[0]["tune"] is True


def test_errors_command_runs_the_failure_analysis(monkeypatch, capsys):
    import pandas as pd

    calls = []
    table = pd.DataFrame([{"feature": "actual", "group": "No Fit", "pairs": 2, "error_rate": 0.5}])
    monkeypatch.setattr("ats_analyzer.errors.run", lambda **kw: calls.append(kw) or table)
    assert main(["errors", "--no-overlap"]) == 0
    assert calls[0]["no_overlap"] is True
    assert "No Fit" in capsys.readouterr().out
