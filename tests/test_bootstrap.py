import numpy as np
import pandas as pd

from ats_analyzer.bootstrap import (
    bootstrap,
    cluster_resamples,
    load_predictions,
    point_metrics,
)
from ats_analyzer.experiments import expected_score, write_predictions
from ats_analyzer.train import classifier_metrics


def _fake(seed=0, n_jobs=30, per_job=4):
    rng = np.random.default_rng(seed)
    n = n_jobs * per_job
    jobs = [f"job {i // per_job}" for i in range(n)]
    labels = rng.integers(0, 3, n)
    probs = rng.dirichlet(np.ones(3), n) + np.eye(3)[labels] * 0.5
    probs /= probs.sum(1, keepdims=True)
    return pd.DataFrame({"job": jobs, "label": labels}), probs


def test_csv_round_trip_matches_classifier_metrics(tmp_path):
    pairs, probs = _fake()
    path = write_predictions(tmp_path / "m.csv", pairs, probs)
    df = pd.read_csv(path)
    assert list(df.columns) == ["row", "job_key", "label", "pred", "roc_score", "rank_score"]
    assert np.allclose(df["rank_score"], expected_score(probs))
    got = point_metrics(df["label"], df["pred"], df["roc_score"], df["rank_score"])
    want = classifier_metrics(pairs["label"], probs)
    assert np.isclose(got["macro_f1"], want["macro_f1"], atol=1e-4)
    assert np.isclose(got["roc_auc"], want["roc_auc"], atol=1e-4)
    assert np.isclose(got["spearman"], want["spearman"], atol=1e-4)


def test_explicit_pred_is_kept(tmp_path):
    pairs, probs = _fake()
    path = write_predictions(tmp_path / "c.csv", pairs, probs, np.zeros(len(pairs), int))
    assert (pd.read_csv(path)["pred"] == 0).all()


def test_resamples_take_whole_jobs():
    keys = np.repeat(["a", "b", "c"], [2, 3, 5])
    for idx in cluster_resamples(keys, 20, seed=1):
        picked = keys[idx]
        for k, size in {"a": 2, "b": 3, "c": 5}.items():
            assert (picked == k).sum() % size == 0


def test_intervals_contain_point_and_self_difference_is_zero(tmp_path):
    pairs, probs = _fake()
    write_predictions(tmp_path / "modernbert.csv", pairs, probs)
    write_predictions(tmp_path / "modernbert_cuts.csv", pairs, probs)
    other = np.full_like(probs, 1 / 3) + np.random.default_rng(1).normal(0, 0.01, probs.shape)
    write_predictions(tmp_path / "tfidf_resume.csv", pairs, np.abs(other))
    preds = load_predictions(tmp_path)
    table, diffs = bootstrap(preds, n=200, seed=0)
    assert ((table["lo"] <= table["estimate"]) & (table["estimate"] <= table["hi"])).all()
    same = diffs[(diffs["a"] == "modernbert_cuts") & (diffs["b"] == "modernbert")]
    assert len(same) == 3
    assert (same[["diff", "lo", "hi"]] == 0).all().all()
    assert set(diffs["b"]) == {"tfidf_resume", "modernbert"}
