import numpy as np
import pandas as pd
import pytest

from ats_analyzer.evaluate import (
    apply_cuts,
    extraction_prf,
    gold_metrics,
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


def test_primary_metrics_use_given_labels_instead_of_cuts():
    labels = np.array([0, 1, 2] * 10)
    scores = pd.DataFrame({"combined": np.zeros(30)})
    table, _ = primary_metrics(scores, labels, scores, labels, labels={"combined": labels})
    assert table.iloc[0]["macro_f1"] == pytest.approx(1.0)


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
    kwargs = dict(sample=20, seed=3, train_sample=20, gold_pairs=2)
    run(out_dir=tmp_path / "a", **kwargs)
    run(out_dir=tmp_path / "b", **kwargs)
    primary = pd.read_csv(tmp_path / "a" / "primary.csv")
    assert list(primary["scorer"]) == [*SCORERS, *BASELINES]
    metrics = primary.set_index("scorer")[["spearman", "roc_auc", "macro_f1"]]
    assert pd.isna(metrics.loc["majority_class", "spearman"])
    assert metrics.drop(index="majority_class").notna().all().all()
    assert metrics.loc["majority_class", ["roc_auc", "macro_f1"]].notna().all()
    train_table = pd.read_csv(tmp_path / "a" / "primary_train.csv")
    assert list(train_table["scorer"]) == [*SCORERS, *BASELINES]
    grid = pd.read_csv(tmp_path / "a" / "tuning_grid.csv")
    assert list(grid.columns) == ["cover", "partial", "train_macro_f1", "test_macro_f1"]
    assert len(grid) == 24
    for name in (
        "primary.csv",
        "primary_train.csv",
        "tuning_grid.csv",
        "confusion.csv",
        "extraction.csv",
    ):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    meta_a = json.loads((tmp_path / "a" / "metadata.json").read_text())
    meta_b = json.loads((tmp_path / "b" / "metadata.json").read_text())
    meta_a.pop("date"), meta_b.pop("date")
    assert meta_a == meta_b
    assert meta_a["sample_size"] == 20
    assert "synthetic" not in meta_a
    assert "secondary_jobs" not in meta_a
    assert not (tmp_path / "a" / "secondary.csv").exists()
    assert not list((tmp_path / "a").glob("synthetic*"))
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


def test_tune_config_picks_reranker_cutoffs():
    from ats_analyzer.evaluate import tune_config
    from ats_analyzer.extract import Unit
    from ats_analyzer.match import Candidate
    from ats_analyzer.report import FINAL_FEATURES, Config, Raw

    def raw(cross):
        req = [Unit("Python", 0, "requirement")]
        line = [Unit("Python developer", 0, "experience")]
        return Raw(req, line, [], [], [[Candidate(0, 0.5, cross)]], 0.3)

    raws = [raw(-3.0), raw(0.2), raw(3.0)] * 4
    cfg, f1 = tune_config(raws, [0, 1, 2] * 4, Config())
    assert f1 == 1.0
    assert 0.05 <= cfg.partial_threshold < cfg.cover_threshold <= 0.9
    assert cfg.final_weights["features"] == list(FINAL_FEATURES)
    assert {"requirements", "resume_words", "job_words"} <= set(FINAL_FEATURES)


def test_tuning_grid_scores_every_cutoff_pair():
    from ats_analyzer.evaluate import tune_config, tuning_grid
    from ats_analyzer.extract import Unit
    from ats_analyzer.match import Candidate
    from ats_analyzer.report import Config, Raw

    def raw(cross):
        req = [Unit("Python", 0, "requirement")]
        line = [Unit("Python developer", 0, "experience")]
        return Raw(req, line, [], [], [[Candidate(0, 0.5, cross)]], 0.3)

    raws, labels = [raw(-3.0), raw(0.2), raw(3.0)] * 4, [0, 1, 2] * 4
    grid = tuning_grid(raws, labels, Config(), raws[:6], labels[:6])
    assert list(grid.columns) == ["cover", "partial", "train_macro_f1", "test_macro_f1"]
    assert len(grid) == 24
    assert (grid["partial"] < grid["cover"]).all()
    assert grid["test_macro_f1"].between(0, 1).all()
    best = grid.loc[grid["train_macro_f1"].idxmax()]
    cfg, f1 = tune_config(raws, labels, Config())
    assert (cfg.cover_threshold, cfg.partial_threshold) == (best["cover"], best["partial"])
    assert f1 == best["train_macro_f1"]
    assert "test_macro_f1" not in tuning_grid(raws, labels, Config()).columns


def test_compute_raws_sets_lengths_even_on_old_caches(tmp_path):
    import pickle

    from ats_analyzer.evaluate import compute_raws
    from ats_analyzer.report import Raw

    old = Raw([], [], [], [], [], None)
    del old.resume_words, old.job_words
    cache = tmp_path / "old.pkl"
    cache.write_bytes(pickle.dumps([old]))
    pairs = pd.DataFrame({"resume": ["one two three"], "job": ["a b"]})
    [raw] = compute_raws(pairs, cache)
    assert (raw.resume_words, raw.job_words) == (3, 2)


def test_app_labels_follow_the_learned_step_and_skip_the_fixed_formula():
    from dataclasses import replace

    from ats_analyzer.evaluate import app_labels
    from ats_analyzer.extract import Unit
    from ats_analyzer.match import Candidate
    from ats_analyzer.report import FINAL_FEATURES, Config, Raw

    raw = Raw(
        [Unit("Python", 0, "requirement")],
        [Unit("Python", 0, "x")],
        [],
        [],
        [[Candidate(0, 0.5, 3.0)]],
        0.3,
    )
    n = len(FINAL_FEATURES)
    weights = {
        "features": list(FINAL_FEATURES),
        "mean": [0.0] * n,
        "scale": [1.0] * n,
        "coef": [[0.0] * n] * 3,
        "intercept": [0.0, 0.0, 1.0],
    }
    assert app_labels([raw], Config()) == {}
    assert list(app_labels([raw], replace(Config(), final_weights=weights))["combined"]) == [2]


def test_primary_metrics_report_macro_precision_and_recall():
    labels = np.array([0, 1, 1, 2])
    scores = pd.DataFrame({"combined": np.zeros(4)})
    table, _ = primary_metrics(
        scores, labels, scores, labels, labels={"combined": np.array([0, 0, 1, 2])}
    )
    assert table.iloc[0]["precision"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert table.iloc[0]["recall"] == pytest.approx((1 + 0.5 + 1) / 3)
