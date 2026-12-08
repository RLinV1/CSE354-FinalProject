import functools
import json

import numpy as np
import pandas as pd
import pytest

from ats_analyzer import experiments
from ats_analyzer.experiments import (
    EXPERIMENTS,
    load_experiments,
    resume_lookup_probs,
    save_experiment,
    shuffled_jobs,
    shuffled_resumes,
)


def test_resume_lookup_uses_each_resumes_train_labels():
    train = pd.DataFrame({"resume": ["a", "a", "a", "b"], "label": [2, 2, 0, 1]})
    test = pd.DataFrame({"resume": ["a", "c"]})
    probs = resume_lookup_probs(train, test)
    assert np.allclose(probs[0], [1 / 3, 0, 2 / 3])
    assert np.allclose(probs[1], [0.25, 0.25, 0.5])


def test_saved_experiments_load_as_one_table(tmp_path):
    save_experiment(
        tmp_path,
        "demo",
        {"test": {"accuracy": 0.5, "macro_f1": 0.4, "roc_auc": 0.6, "spearman": 0.1}},
    )
    save_experiment(tmp_path, "other", {"test": {"macro_f1": 0.3}})
    table = load_experiments(tmp_path)
    assert set(table["name"]) == {"demo", "other"}
    assert not [c for c in table.columns if c.startswith("synthetic")]
    demo = table.set_index("name").loc["demo"]
    assert demo["macro_f1"] == 0.4
    assert demo["title"] == "demo"


def test_known_experiment_gets_its_title(tmp_path):
    save_experiment(tmp_path, "tfidf_both", {"test": {"macro_f1": 0.44}})
    row = load_experiments(tmp_path).iloc[0]
    assert row["title"] == EXPERIMENTS["tfidf_both"][0]


def test_known_experiment_uses_current_title_over_saved_one(tmp_path):
    (tmp_path / "tfidf_both.json").write_text(
        json.dumps(
            {
                "name": "tfidf_both",
                "title": "old title",
                "why": "old why",
                "test": {"macro_f1": 0.44},
            }
        ),
        encoding="utf-8",
    )
    row = load_experiments(tmp_path).iloc[0]
    assert (row["title"], row["why"]) == EXPERIMENTS["tfidf_both"]


def test_load_experiments_from_missing_folder(tmp_path):
    assert load_experiments(tmp_path / "none").empty


def test_shuffled_jobs_swaps_jobs_and_keeps_resumes_and_labels():
    test = pd.DataFrame(
        {"resume": list("abcdef"), "job": list("uvwxyz"), "label": [0, 1, 2, 0, 1, 2]}
    )
    out = shuffled_jobs(test, seed=0)
    assert list(out["resume"]) == list(test["resume"])
    assert list(out["label"]) == list(test["label"])
    assert sorted(out["job"]) == sorted(test["job"])
    assert (out["job"].to_numpy() != test["job"].to_numpy()).all()


def test_shuffled_resumes_swaps_resumes_and_keeps_jobs_and_labels():
    test = pd.DataFrame(
        {"resume": list("abcdef"), "job": list("uvwxyz"), "label": [0, 1, 2, 0, 1, 2]}
    )
    out = shuffled_resumes(test, seed=0)
    assert list(out["job"]) == list(test["job"])
    assert list(out["label"]) == list(test["label"])
    assert sorted(out["resume"]) == sorted(test["resume"])
    assert (out["resume"].to_numpy() != test["resume"].to_numpy()).all()


def test_records_keep_the_resume_swap_score(tmp_path):
    save_experiment(
        tmp_path,
        "tfidf_both",
        {"test": {"macro_f1": 0.44}, "shuffled_resumes": {"macro_f1": 0.35, "roc_auc": 0.55}},
    )
    table = load_experiments(tmp_path).set_index("name")
    assert table.loc["tfidf_both", "resume_swap_macro_f1"] == 0.35
    assert table.loc["tfidf_both", "resume_swap_roc_auc"] == 0.55


def test_records_flag_job_blind_and_job_swap_scores(tmp_path):
    save_experiment(
        tmp_path,
        "tfidf_both",
        {"test": {"macro_f1": 0.44}, "shuffled_jobs": {"macro_f1": 0.43, "roc_auc": 0.64}},
    )
    save_experiment(tmp_path, "resume_lookup", {"test": {"macro_f1": 0.42}})
    table = load_experiments(tmp_path).set_index("name")
    assert table.loc["tfidf_both", "shuffled_macro_f1"] == 0.43
    assert table.loc["tfidf_both", "shuffled_roc_auc"] == 0.64
    assert not table.loc["tfidf_both", "job_blind"]
    assert table.loc["resume_lookup", "job_blind"]


def test_lenient_skill_matching_counts_skills_inside_phrases():
    from ats_analyzer.experiments import lenient_prf

    predicted = [["built pipelines in Python and SQL", "teamwork"], ["java"]]
    gold = [{"python", "sql", "docker"}, {"java", "c"}]
    precision, recall, f1 = lenient_prf(predicted, gold)
    assert precision == 2 / 3
    assert recall == 3 / 5
    assert round(f1, 4) == round(2 * (2 / 3) * (3 / 5) / (2 / 3 + 3 / 5), 4)


def test_lenient_skill_matching_needs_whole_words():
    from ats_analyzer.experiments import lenient_prf

    assert lenient_prf([["javascript"]], [{"java"}]) == (0.0, 0.0, 0.0)


def test_every_model_candidate_is_a_named_experiment():
    from ats_analyzer.experiments import FINETUNES, PIPELINES

    for name in [*FINETUNES, *PIPELINES, "skill_extractors"]:
        assert name in EXPERIMENTS
    assert {"finetune_minilm", "finetune_jobbert", "finetune_bge_reranker"} <= set(FINETUNES)


def test_fine_tune_rows_name_their_base_model_and_method(tmp_path):
    save_experiment(
        tmp_path,
        "finetune_jobbert",
        {"test": {"macro_f1": 0.4}, "training": {"settings": {"base": "jobbert", "lora_rank": 0}}},
    )
    save_experiment(tmp_path, "tfidf_both", {"test": {"macro_f1": 0.44}})
    rows = load_experiments(tmp_path).set_index("name")
    assert rows.loc["finetune_jobbert", "base_model"] == "jobbert"
    assert rows.loc["finetune_jobbert", "lora_rank"] == 0
    assert pd.isna(rows.loc["tfidf_both", "base_model"])


def test_rows_say_which_round_of_experiments_they_belong_to(tmp_path):
    for name in (
        "pipeline_minilm",
        "finetune_deberta",
        "tfidf_both",
        "pipeline_large",
        "finetune_minilm",
    ):
        save_experiment(tmp_path, name, {"test": {"macro_f1": 0.4}})
    rounds = load_experiments(tmp_path).set_index("name")["round"].to_dict()
    assert rounds == {
        "pipeline_minilm": 1,
        "finetune_deberta": 1,
        "tfidf_both": 1,
        "pipeline_large": 2,
        "finetune_minilm": 2,
    }


def test_skill_comparison_loads_from_its_record(tmp_path):
    from ats_analyzer.experiments import load_skill_comparison

    assert load_skill_comparison(tmp_path) == []
    rows = [{"method": "skill_list", "precision": 0.1, "recall": 0.2, "f1": 0.13}]
    save_experiment(tmp_path, "skill_extractors", {"skills": rows, "jobs": 3})
    assert load_skill_comparison(tmp_path) == rows


def test_a_saved_attempt_keeps_its_own_title_and_round(tmp_path):
    record = {"title": "Large model, first try", "round": 2, "test": {"macro_f1": 0.4}}
    (tmp_path / "finetune_deberta_large_backwards.json").write_text(
        json.dumps({"name": "finetune_deberta_large_backwards", **record}), encoding="utf-8"
    )
    row = load_experiments(tmp_path).iloc[0]
    assert (row["title"], row["round"]) == ("Large model, first try", 2)


def fake_fit_pairs(monkeypatch):
    def load(split, sample=None, seed=0):
        n = 200 if split == "train" else 80
        df = pd.DataFrame(
            {
                "resume": [f"r{i % 20}" for i in range(n)],
                "job": [f"{split} job {i % 7}" for i in range(n)],
                "label": [i % 3 for i in range(n)],
            }
        )
        return df.sample(n=min(sample, len(df)), random_state=seed) if sample else df

    monkeypatch.setattr("ats_analyzer.data.load_fit_pairs", load)


def test_no_overlap_splits_share_no_resume(monkeypatch):
    fake_fit_pairs(monkeypatch)
    train, test = experiments._splits(no_overlap=True)
    assert not set(train["resume"]) & set(test["resume"])
    assert len(test) > 0 and len(train) > 0
    full_train, full_test = experiments._splits()
    assert (len(full_train), len(full_test)) == (200, 80)


def test_no_overlap_resumes_split_any_sample(monkeypatch):
    fake_fit_pairs(monkeypatch)
    keep_train, keep_test = experiments.no_overlap_resumes()
    assert not keep_train & keep_test
    train, test = experiments._splits(no_overlap=True)
    assert set(train["resume"]) <= keep_train and set(test["resume"]) <= keep_test


class Scored(Exception):
    pass


def record_pairs(monkeypatch):
    seen = []

    def compute(pairs, cache, k=5):
        seen.append(pairs)
        if len(seen) == 2:
            raise Scored
        return []

    monkeypatch.setattr("ats_analyzer.evaluate.compute_raws", compute)
    return seen


@pytest.mark.parametrize("name", ["pipeline", "stacked", "evaluate"])
def test_fair_runs_only_send_fair_pairs_to_the_models(monkeypatch, tmp_path, name):
    from ats_analyzer import evaluate

    fake_fit_pairs(monkeypatch)
    seen = record_pairs(monkeypatch)
    keep_train, keep_test = experiments.no_overlap_resumes()
    run = {
        "pipeline": lambda: experiments.run_pipeline(cache=tmp_path, no_overlap=True),
        "stacked": lambda: experiments.run_stacked_scores(cache=tmp_path, no_overlap=True),
        "evaluate": lambda: evaluate.run(out_dir=tmp_path, no_overlap=True),
    }[name]
    with pytest.raises(Scored):
        run()
    train, test = seen
    assert len(train) and len(test)
    assert set(train["resume"]) <= keep_train
    assert set(test["resume"]) <= keep_test


@pytest.mark.parametrize("name", ["pipeline", "stacked"])
def test_pipeline_runs_also_score_the_test_pairs_with_wrong_jobs(monkeypatch, tmp_path, name):
    fake_fit_pairs(monkeypatch)
    seen = []

    def compute(pairs, cache, k=5):
        seen.append((pairs, cache))
        if len(seen) == 3:
            raise Scored
        return []

    monkeypatch.setattr("ats_analyzer.evaluate.compute_raws", compute)
    run = {
        "pipeline": lambda: experiments.run_pipeline(cache=tmp_path, no_overlap=True),
        "stacked": lambda: experiments.run_stacked_scores(cache=tmp_path, no_overlap=True),
    }[name]
    with pytest.raises(Scored):
        run()
    (_, _), (test, _), (wrong, cache) = seen
    assert cache.name == f"test_{len(test)}_0_shuffled_jobs.pkl"
    assert list(wrong["resume"]) == list(test["resume"])
    assert list(wrong["label"]) == list(test["label"])
    assert (wrong["job"].to_numpy() != test["job"].to_numpy()).all()


@pytest.mark.parametrize(
    ("no_overlap", "folder"),
    [(False, "fit-classifier-large"), (True, "fit-classifier-large-no-overlap")],
)
def test_large_classifier_trains_into_its_split_folder(monkeypatch, tmp_path, no_overlap, folder):
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path / "app-model"))
    seen = []

    def fake_finetune(settings, model_dir, skip_training, no_overlap):
        seen.append(model_dir)
        return {"test": {}}

    monkeypatch.setattr(experiments, "run_finetune", fake_finetune)
    experiments.run("finetune_deberta_large", out_dir=tmp_path, no_overlap=no_overlap)
    assert seen == [tmp_path / folder]


@pytest.mark.models
def test_skill_tagger_reads_lines_longer_than_the_model_limit():
    from ats_analyzer.experiments import SKILL_MODELS, _skill_tagger, skill_phrases

    line = "Experience building data pipelines in Python and managing a team of engineers. "
    tagger = _skill_tagger(SKILL_MODELS[0], -1)
    assert skill_phrases(tagger(line)) == ["building data pipeline", "managing a team of engineers"]
    spans = tagger(line * 60)
    assert spans[-1]["end"] > len(line * 60) - len(line)


def test_skill_phrases_join_a_begin_tag_with_its_inside_tags():
    from ats_analyzer.experiments import skill_phrases

    spans = [
        {"entity_group": "B", "word": "building", "start": 0, "end": 8},
        {"entity_group": "I", "word": "data pipeline", "start": 9, "end": 22},
        {"entity_group": "I", "word": "teams", "start": 40, "end": 45},
        {"entity_group": "B", "word": "SQL", "start": 50, "end": 53},
    ]
    assert skill_phrases(spans) == ["building data pipeline", "teams", "SQL"]


def test_finetune_records_the_test_confusion_matrix(monkeypatch, tmp_path):
    pairs = pd.DataFrame({"resume": list("abc"), "job": list("xyz"), "label": [0, 1, 2]})
    monkeypatch.setattr(experiments, "_splits", lambda: (pairs, pairs))
    monkeypatch.setattr(
        experiments, "resume_disjoint_split", lambda train, test: (pairs, pairs, pairs)
    )
    monkeypatch.setattr(experiments, "train_classifier", lambda *a: {"history": []})
    monkeypatch.setattr(
        experiments, "load_classifier", functools.cache(lambda path: ("model", "tok"))
    )
    monkeypatch.setattr(
        experiments,
        "predict_probs",
        lambda model, tok, resumes, jobs, max_length: np.eye(3)[[0, 2, 2]],
    )
    out = experiments.run_finetune(experiments.TrainSettings(), tmp_path, no_overlap=True)
    assert out["confusion"] == [
        {"actual": "No Fit", "No Fit": 1, "Potential Fit": 0, "Good Fit": 0},
        {"actual": "Potential Fit", "No Fit": 0, "Potential Fit": 0, "Good Fit": 1},
        {"actual": "Good Fit", "No Fit": 0, "Potential Fit": 0, "Good Fit": 1},
    ]
