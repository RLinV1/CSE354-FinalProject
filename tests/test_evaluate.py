import numpy as np
import pandas as pd
import pytest

from ats_analyzer.evaluate import (
    apply_cuts,
    extraction_prf,
    gold_metrics,
    ndcg_by_job,
    primary_metrics,
    select_cuts,
)


def test_select_cuts_separates_three_bands():
    scores = np.array([0.1, 0.15, 0.2, 0.5, 0.55, 0.6, 0.9, 0.95])
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    lo, hi = select_cuts(scores, labels)
    assert list(apply_cuts(scores, (lo, hi))) == list(labels)


def test_primary_metrics_never_read_test_labels():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"a": rng.random(60), "b": rng.random(60)})
    train_labels = rng.integers(0, 3, 60)
    test = pd.DataFrame({"a": rng.random(30), "b": rng.random(30)})
    test_labels = rng.integers(0, 3, 30)
    first, cuts_first = primary_metrics(train, train_labels, test, test_labels)
    _, cuts_second = primary_metrics(train, train_labels, test, rng.permutation(test_labels))
    assert cuts_first == cuts_second
    assert list(first["scorer"]) == ["a", "b"]
    assert {"spearman", "roc_auc", "macro_f1"} <= set(first.columns)


def test_primary_metrics_perfect_scorer():
    labels = np.array([0, 0, 1, 1, 2, 2] * 5)
    scores = pd.DataFrame({"perfect": labels / 2.0})
    table, _ = primary_metrics(scores, labels, scores, labels)
    row = table.iloc[0]
    assert row["spearman"] == pytest.approx(1.0)
    assert row["roc_auc"] == pytest.approx(1.0)
    assert row["macro_f1"] == pytest.approx(1.0)


def test_ndcg_by_job_known_values():
    df = pd.DataFrame(
        {
            "job_id": [1] * 3 + [2] * 3 + [3] * 2,
            "final_score": [3, 2, 1, 3, 2, 1, 1, 0],
            "s": [0.9, 0.5, 0.1, 0.1, 0.5, 0.9, 0.2, 0.1],
        }
    )
    result = ndcg_by_job(df, ["s"], k=10, min_candidates=3)
    reversed_job = (1 / np.log2(2) + 2 / np.log2(3) + 3 / np.log2(4)) / (
        3 / np.log2(2) + 2 / np.log2(3) + 1 / np.log2(4)
    )
    assert result.loc[0, "jobs"] == 2
    assert result.loc[0, "ndcg@10"] == pytest.approx((1.0 + reversed_job) / 2)


def test_extraction_prf_micro_counts():
    predicted = [{"python", "sql", "excel"}, {"java"}]
    gold = [{"python", "sql", "aws"}, {"java", "go"}]
    p, r, f = extraction_prf(predicted, gold)
    assert p == pytest.approx(3 / 4)
    assert r == pytest.approx(3 / 5)
    assert f == pytest.approx(2 * p * r / (p + r))


def test_gold_metrics_reports_false_support_on_vocab_only():
    gold = pd.DataFrame(
        {
            "label": ["supported", "not supported", "not supported", "supported"],
            "vocab_only": [False, True, True, False],
        }
    )
    preds = {"cross": [True, True, False, True], "nli": [True, False, False, False]}
    table = gold_metrics(gold, preds).set_index("method")
    assert table.loc["cross", "accuracy"] == pytest.approx(0.75)
    assert table.loc["cross", "false_support_vocab_only"] == pytest.approx(0.5)
    assert table.loc["nli", "false_support_vocab_only"] == pytest.approx(0.0)
    assert table.loc["nli", "f1"] == pytest.approx(2 / 3)


@pytest.mark.models
@pytest.mark.data
def test_tiny_run_is_reproducible(tmp_path, monkeypatch):
    import json

    from ats_analyzer.evaluate import BASELINES, SCORERS, run

    monkeypatch.chdir(tmp_path)
    kwargs = dict(sample=20, seed=3, train_sample=20, jobs=2, per_job=10, gold_pairs=2)
    run(out_dir=tmp_path / "a", **kwargs)
    run(out_dir=tmp_path / "b", **kwargs)
    primary = pd.read_csv(tmp_path / "a" / "primary.csv")
    assert list(primary["scorer"]) == [*SCORERS, *BASELINES]
    assert primary[["spearman", "roc_auc", "macro_f1"]].notna().all().all()
    for name in (
        "primary.csv",
        "confusion.csv",
        "hypothesis_forms.csv",
        "secondary.csv",
        "extraction.csv",
        "synthetic_pairs.csv",
    ):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    meta_a = json.loads((tmp_path / "a" / "metadata.json").read_text())
    meta_b = json.loads((tmp_path / "b" / "metadata.json").read_text())
    meta_a.pop("date"), meta_b.pop("date")
    assert meta_a == meta_b
    assert meta_a["sample_size"] == 20
    template = pd.read_csv(tmp_path / "data" / "gold_requirements_to_label.csv")
    assert {"requirement", "evidence", "label", "vocab_only"} <= set(template.columns)


def test_primary_metrics_reports_accuracy():
    labels = np.array([0, 0, 1, 1, 2, 2] * 5)
    scores = pd.DataFrame({"perfect": labels / 2.0})
    table, _ = primary_metrics(scores, labels, scores, labels)
    assert table.iloc[0]["accuracy"] == pytest.approx(1.0)


def test_majority_baseline_predicts_most_common_label():
    labels = np.array([0] * 6 + [1] * 2 + [2] * 2)
    scores = pd.DataFrame({"majority_class": np.zeros(len(labels))})
    table, _ = primary_metrics(scores, labels, scores, labels)
    row = table.iloc[0]
    assert row["accuracy"] == pytest.approx(0.6)
    assert row["roc_auc"] == pytest.approx(0.5)


def test_confusion_table_uses_label_names():
    from ats_analyzer.evaluate import confusion_table

    table = confusion_table([0, 1, 2, 2], [0, 2, 2, 1])
    assert list(table.columns) == ["actual", "No Fit", "Potential Fit", "Good Fit"]
    assert list(table["actual"]) == ["No Fit", "Potential Fit", "Good Fit"]
    good = table.set_index("actual").loc["Good Fit"]
    assert good["Good Fit"] == 1 and good["Potential Fit"] == 1


def test_synthetic_summary_counts_correct_answers():
    from ats_analyzer.evaluate import synthetic_summary

    pairs = pd.DataFrame(
        {"expected_label": ["Good Fit", "No Fit"], "predicted_label": ["Good Fit", "Potential Fit"]}
    )
    reqs = pd.DataFrame(
        {
            "expected_status": ["covered", "missing", "partial", "covered"],
            "predicted_status": ["covered", "missing", "missing", "partial"],
        }
    )
    summary = synthetic_summary(pairs, reqs)
    assert summary["pair_accuracy"] == pytest.approx(0.5)
    assert summary["requirement_accuracy"] == pytest.approx(0.5)
    assert summary["covered_detection_accuracy"] == pytest.approx(0.75)
    assert summary["pairs"] == 2 and summary["requirements"] == 4


def test_synthetic_set_is_complete():
    from ats_analyzer.evaluate import SYNTHETIC_DIR

    labels = pd.read_csv(SYNTHETIC_DIR / "labels.csv")
    reqs = pd.read_csv(SYNTHETIC_DIR / "requirement_labels.csv")
    assert len(labels) == 15
    assert set(labels["expected_label"]) == {"Good Fit", "Potential Fit", "No Fit"}
    for row in labels.itertuples():
        assert (SYNTHETIC_DIR / "resumes" / row.resume).exists()
        assert (SYNTHETIC_DIR / "jobs" / row.job).exists()
    assert set(reqs["resume"]) == set(labels["resume"])
    assert set(reqs["expected_status"]) == {"covered", "partial", "missing"}


def test_synthetic_jobs_segment_into_their_bullets():
    from ats_analyzer.data import load_skill_dictionary
    from ats_analyzer.evaluate import SYNTHETIC_DIR
    from ats_analyzer.extract import segment_job

    skills = load_skill_dictionary()
    for path in sorted((SYNTHETIC_DIR / "jobs").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        bullets = [line[2:].strip() for line in text.splitlines() if line.startswith("- ")]
        assert [u.text for u in segment_job(text, skills)] == bullets, path.name
