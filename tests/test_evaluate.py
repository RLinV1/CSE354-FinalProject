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
    kwargs = dict(sample=20, seed=3, train_sample=20, jobs=2, per_job=10)
    run(out_dir=tmp_path / "a", **kwargs)
    run(out_dir=tmp_path / "b", **kwargs)
    primary = pd.read_csv(tmp_path / "a" / "primary.csv")
    assert list(primary["scorer"]) == [*SCORERS, *BASELINES]
    metrics = ["spearman", "roc_auc", "macro_f1"]
    by_scorer = primary.set_index("scorer")
    assert by_scorer.loc[list(SCORERS), metrics].notna().all().all()
    # the majority-class baseline scores every pair 0.0, so its Spearman is undefined by design
    assert by_scorer.loc["majority_class", ["roc_auc", "macro_f1"]].notna().all()
    assert np.isnan(by_scorer.loc["majority_class", "spearman"])
    assert by_scorer.loc["random_baseline", metrics].notna().all()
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
    assert not (tmp_path / "data" / "gold_requirements_to_label.csv").exists()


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


def test_gold_metrics_reports_precision_and_recall():
    gold = pd.DataFrame(
        {
            "label": ["supported", "supported", "not supported", "not supported"],
            "vocab_only": ["", "False", "True", "True"],
        }
    )
    table = gold_metrics(gold, {"m": [True, False, True, False]}).set_index("method")
    assert table.loc["m", "precision"] == pytest.approx(0.5)
    assert table.loc["m", "recall"] == pytest.approx(0.5)
    assert table.loc["m", "false_support_vocab_only"] == pytest.approx(0.5)


def test_gold_metrics_reads_vocab_only_as_text_bool_or_blank():
    gold = pd.DataFrame(
        {
            "label": ["not supported"] * 4,
            "vocab_only": ["True", " true ", np.nan, False],
        }
    )
    table = gold_metrics(gold, {"m": [True, False, True, True]})
    assert table.loc[0, "false_support_vocab_only"] == pytest.approx(0.5)


def make_gold_raw(entailments, bis=None, texts=None, tag=""):
    from ats_analyzer.extract import Unit
    from ats_analyzer.match import Candidate
    from ats_analyzer.report import Raw

    bis = bis or [0.1] * len(entailments)
    reqs = [Unit(f"requirement {tag}{i}", i, "requirement") for i in range(len(entailments))]
    units = [
        Unit((texts or {}).get(i, f"resume evidence line number {tag}{i}"), i, "experience")
        for i in range(len(entailments))
    ]
    cands = [[Candidate(i, bis[i], 1.0)] for i in range(len(entailments))]
    p = [[{"entailment": e, "neutral": 1 - e, "contradiction": 0.0}] for e in entailments]
    return Raw(reqs, units, [], [], cands, {"raw": p}, 0.5)


def test_gold_candidates_are_bucketed_and_balanced(tmp_path):
    from ats_analyzer.evaluate import build_gold_candidates

    n = 200
    entailments = [0.9, 0.3, 0.05, 0.05] * (n // 4)
    bis = [0.5, 0.5, 0.9, 0.1] * (n // 4)
    raws = [
        make_gold_raw(entailments[i : i + 20], bis[i : i + 20], tag=f"{i}-")
        for i in range(0, n, 20)
    ]
    path = tmp_path / "gold.csv"
    count = build_gold_candidates(raws, path, target=40, seed=1)
    table = pd.read_csv(path, keep_default_na=False)
    assert count == len(table) == 40
    assert list(table.columns) == [
        "pair_id",
        "requirement",
        "evidence",
        "bucket",
        "label",
        "vocab_only",
        "note",
    ]
    assert (table[["label", "vocab_only", "note"]] == "").all().all()
    counts = table["bucket"].value_counts().to_dict()
    assert counts == {"high": 14, "mid": 10, "hard_negative": 8, "low": 8}
    assert set(table["pair_id"]) <= set(range(10))


def test_gold_candidates_split_low_rows_by_bi_similarity():
    from ats_analyzer.evaluate import gold_bucket

    assert gold_bucket(0.9, 0.0, 0.5) == "high"
    assert gold_bucket(0.5, 0.0, 0.5) == "high"
    assert gold_bucket(0.3, 0.9, 0.5) == "mid"
    assert gold_bucket(0.14, 0.9, 0.5) == "hard_negative"
    assert gold_bucket(0.14, 0.1, 0.5) == "low"


def test_gold_candidates_skip_short_and_duplicate_evidence(tmp_path):
    from ats_analyzer.evaluate import build_gold_candidates

    raw = make_gold_raw(
        [0.9, 0.9, 0.9],
        texts={0: "Python", 1: "Wrote Python services daily", 2: "Wrote Python services daily"},
    )
    raw.reqs[2] = raw.reqs[1]
    count = build_gold_candidates([raw], tmp_path / "gold.csv", target=10)
    table = pd.read_csv(tmp_path / "gold.csv")
    assert count == 1
    assert table.loc[0, "evidence"] == "Wrote Python services daily"


def test_gold_candidates_are_reproducible_and_use_given_pair_ids(tmp_path):
    from ats_analyzer.evaluate import build_gold_candidates

    raws = [make_gold_raw([0.9, 0.3, 0.05, 0.9, 0.3, 0.05] * 3, tag=f"{p}-") for p in range(3)]
    build_gold_candidates(raws, tmp_path / "a.csv", target=6, seed=4, pair_ids=[10, 20, 30])
    build_gold_candidates(raws, tmp_path / "b.csv", target=6, seed=4, pair_ids=[10, 20, 30])
    assert (tmp_path / "a.csv").read_text() == (tmp_path / "b.csv").read_text()
    assert set(pd.read_csv(tmp_path / "a.csv")["pair_id"]) <= {10, 20, 30}


def test_gold_candidates_need_raw_probabilities(tmp_path):
    from ats_analyzer.evaluate import build_gold_candidates

    raw = make_gold_raw([0.9])
    raw.probs = {"template": raw.probs["raw"]}
    with pytest.raises(ValueError, match="raw"):
        build_gold_candidates([raw], tmp_path / "gold.csv")


def test_gold_quotas_move_a_shortfall_to_other_buckets():
    from ats_analyzer.evaluate import gold_quotas

    full = gold_quotas(100, {"high": 100, "mid": 100, "hard_negative": 100, "low": 100})
    assert full == {"high": 35, "mid": 25, "hard_negative": 20, "low": 20}
    short = gold_quotas(100, {"high": 100, "mid": 100, "hard_negative": 3, "low": 100})
    assert sum(short.values()) == 100 and short["hard_negative"] == 3
    assert gold_quotas(100, {"high": 5, "mid": 0, "hard_negative": 0, "low": 2}) == {
        "high": 5,
        "mid": 0,
        "hard_negative": 0,
        "low": 2,
    }


def test_select_gold_pairs_prefers_fit_pairs():
    from ats_analyzer.evaluate import select_gold_pairs

    pairs = pd.DataFrame({"label": [0] * 10 + [1] * 4 + [2] * 4, "resume": "r", "job": "j"})
    picked = select_gold_pairs(pairs, 6, seed=0)
    assert len(picked) == 6 and (picked["label"] > 0).all()
    assert len(select_gold_pairs(pairs, 12, seed=0)) == 12
    assert (select_gold_pairs(pairs, 12, seed=0)["label"] > 0).sum() == 8


def test_tune_config_searches_the_variants_in_the_raws():
    from ats_analyzer.evaluate import tune_config
    from ats_analyzer.report import Config

    raws = []
    for e in (0.9, 0.8, 0.2, 0.1):
        raw = make_gold_raw([e, e])
        raw.probs = {"raw+w1": raw.probs["raw"]}
        raws.append(raw)
    cfg, f1 = tune_config(raws, [2, 2, 0, 0], Config())
    assert (cfg.hypothesis_form, cfg.premise_window) == ("raw", 1)
    assert f1 > 0


def test_tune_config_tunes_coverage_weight_last():
    from ats_analyzer.evaluate import COVERAGE_WEIGHT_GRID, tune_config
    from ats_analyzer.report import Config

    raws = []
    for e in (0.9, 0.8, 0.2, 0.1):
        raw = make_gold_raw([e, e])
        raw.probs = {"raw": raw.probs["raw"]}
        raws.append(raw)
    cfg, f1 = tune_config(raws, [2, 2, 0, 0], Config())
    assert cfg.coverage_weight in COVERAGE_WEIGHT_GRID
    assert f1 > 0


def test_prediction_csv_round_trips_to_primary_metrics(tmp_path):
    from ats_analyzer.evaluate import metrics_from_predictions, write_predictions

    rng = np.random.default_rng(1)
    train = pd.DataFrame({"s": rng.random(60)})
    train_labels = rng.integers(0, 3, 60)
    test = pd.DataFrame({"s": rng.random(30), "job": [f"job {i % 4}" for i in range(30)]})
    test_labels = rng.integers(0, 3, 30)
    table, cuts = primary_metrics(train, train_labels, test[["s"]], test_labels)
    write_predictions(test, test_labels, test[["s"]], cuts, tmp_path)
    frame = pd.read_csv(tmp_path / "pipeline_s.csv")
    assert list(frame.columns) == ["row", "job_key", "label", "pred", "roc_score", "rank_score"]
    assert frame["job_key"].nunique() == 4 and (frame["job_key"].str.len() == 12).all()
    got = metrics_from_predictions(frame)
    row = table.iloc[0]
    for name in ("macro_f1", "roc_auc", "spearman"):
        assert got[name] == pytest.approx(row[name])


def test_gold_check_formats_pairs_like_the_pipeline(monkeypatch, tmp_path):
    from ats_analyzer import evaluate, match
    from ats_analyzer.report import Config

    class Cross:
        pairs = None

        def predict(self, pairs, **kwargs):
            Cross.pairs = list(pairs)
            return np.array([5.0, -5.0])

    class Nli:
        model = type(
            "M",
            (),
            {
                "config": type(
                    "C", (), {"id2label": {0: "entailment", 1: "neutral", 2: "contradiction"}}
                )()
            },
        )()

        def predict(self, pairs, **kwargs):
            return np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])

    models = type("Models", (), {"cross": Cross(), "nli": Nli()})()
    monkeypatch.setattr(evaluate, "_resources", lambda: (models, None, None))
    monkeypatch.setattr(match, "CROSS_MODEL", match.QWEN3_RERANKER)
    gold = tmp_path / "gold.csv"
    pd.DataFrame(
        {
            "requirement": ["Python", "Kubernetes"],
            "evidence": ["Wrote Python", "Likes pottery"],
            "label": ["supported", "not supported"],
            "vocab_only": ["", "True"],
            "note": ["", ""],
        }
    ).to_csv(gold, index=False)
    table = evaluate.gold_check(Config(), gold).set_index("method")
    assert Cross.pairs == [
        match.qwen3_reranker_pair("Python", "Wrote Python"),
        match.qwen3_reranker_pair("Kubernetes", "Likes pottery"),
    ]
    assert table.loc["cross_encoder", "accuracy"] == pytest.approx(1.0)
    assert table.loc["nli_raw", "recall"] == pytest.approx(1.0)
    assert {"precision", "recall"} <= set(table.columns)


def test_gold_check_without_labels_is_none(tmp_path):
    from ats_analyzer.evaluate import gold_check
    from ats_analyzer.report import Config

    path = tmp_path / "gold.csv"
    assert gold_check(Config(), path) is None
    pd.DataFrame({"requirement": ["a"], "evidence": ["b"], "label": [None]}).to_csv(
        path, index=False
    )
    assert gold_check(Config(), path) is None
