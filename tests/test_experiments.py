import json

import numpy as np
import pandas as pd

from ats_analyzer.experiments import (
    EXPERIMENTS,
    load_experiments,
    resume_lookup_probs,
    save_experiment,
    shuffled_jobs,
    synthetic_classifier,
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
    save_experiment(tmp_path, "nli_only", {"synthetic": {"requirement_accuracy": 0.6}})
    table = load_experiments(tmp_path)
    assert set(table["name"]) == {"demo", "nli_only"}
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


def test_synthetic_classifier_scores_every_pair():
    def always_good(resumes, jobs):
        return np.tile([0.1, 0.1, 0.8], (len(list(resumes)), 1))

    rows, accuracy = synthetic_classifier(always_good)
    assert len(rows) == 15
    assert set(rows["predicted_label"]) == {"Good Fit"}
    assert accuracy == 5 / 15


def test_shuffled_jobs_swaps_jobs_and_keeps_resumes_and_labels():
    test = pd.DataFrame(
        {"resume": list("abcdef"), "job": list("uvwxyz"), "label": [0, 1, 2, 0, 1, 2]}
    )
    out = shuffled_jobs(test, seed=0)
    assert list(out["resume"]) == list(test["resume"])
    assert list(out["label"]) == list(test["label"])
    assert sorted(out["job"]) == sorted(test["job"])
    assert (out["job"].to_numpy() != test["job"].to_numpy()).all()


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
    screens = [v for k, v in PIPELINES.items() if k.startswith("screen_")]
    assert len({s[1] for s in screens}) == 1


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
        "screen_bi_mpnet",
        "finetune_minilm",
        "screen_bi_qwen3",
        "pipeline_8gb",
        "finetune_modernbert_nli",
    ):
        save_experiment(tmp_path, name, {"test": {"macro_f1": 0.4}})
    rounds = load_experiments(tmp_path).set_index("name")["round"].to_dict()
    assert rounds == {
        "pipeline_minilm": 1,
        "finetune_deberta": 1,
        "tfidf_both": 1,
        "screen_bi_mpnet": 2,
        "finetune_minilm": 2,
        "screen_bi_qwen3": 3,
        "pipeline_8gb": 3,
        "finetune_modernbert_nli": 3,
    }


def test_experiment_3_names_are_registered():
    from ats_analyzer.experiments import FINETUNES, PIPELINES, ROUND_3

    assert ROUND_3 == {
        "screen_bge_large",
        "screen_bi_qwen3",
        "screen_cross_qwen3",
        "screen_nli_zeroshot",
        "pipeline_8gb",
        "finetune_modernbert_nli",
        "ensemble_modernbert",
    }
    for name in ROUND_3:
        assert name in EXPERIMENTS
        assert name in {*PIPELINES, *FINETUNES, "ensemble_modernbert"}
    assert "8 GB" in EXPERIMENTS["pipeline_8gb"][0]


def test_experiment_3_screens_swap_one_model_of_the_bge_baseline():
    from ats_analyzer.experiments import PIPELINES

    base = PIPELINES["screen_bge_large"]
    assert base[0] == (
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-reranker-v2-m3",
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    )
    assert base[1:] == (400, 500)
    swaps = {
        "screen_bi_qwen3": (0, "Qwen/Qwen3-Embedding-0.6B"),
        "screen_cross_qwen3": (1, "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"),
        "screen_nli_zeroshot": (2, "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"),
    }
    for name, (slot, model) in swaps.items():
        names, test, train = PIPELINES[name]
        assert (test, train) == (400, 500)
        assert names[slot] == model
        assert [n for i, n in enumerate(names) if i != slot] == [
            n for i, n in enumerate(base[0]) if i != slot
        ]


def test_pipeline_8gb_runs_the_configured_models_on_all_test_pairs():
    from ats_analyzer import match
    from ats_analyzer.experiments import PIPELINES

    names, test, train = PIPELINES["pipeline_8gb"]
    assert names == (match.BI_MODEL, match.CROSS_MODEL, match.NLI_MODEL)
    assert (test, train) == (None, 1000)


def test_earlier_finetunes_keep_their_original_recipes():
    from ats_analyzer.experiments import FINETUNES
    from ats_analyzer.train import FIT_LARGE, FIT_MODERNBERT, TrainSettings

    settings, folder = FINETUNES["finetune_deberta_large"]
    assert (settings.base, settings.max_length, settings.batch, settings.accum) == (
        FIT_LARGE,
        512,
        4,
        4,
    )
    assert settings.epochs == 3 and folder == "fit-classifier-large"
    assert FINETUNES["finetune_bge_reranker"][0].max_length == 512
    assert FINETUNES["finetune_modernbert_nli"] == (TrainSettings(), None)
    assert FINETUNES["finetune_modernbert_nli"][0].base == FIT_MODERNBERT


def test_pipeline_record_includes_gold_metrics(monkeypatch):
    from ats_analyzer import data, evaluate, match
    from ats_analyzer.experiments import run_pipeline

    seen = []
    pairs = pd.DataFrame({"resume": ["r"], "job": ["j"], "label": [1]})
    table = pd.DataFrame({"scorer": ["combined"], "macro_f1": [0.5], "roc_auc": [0.6]})
    monkeypatch.setattr(data, "load_fit_pairs", lambda *a, **k: pairs)
    monkeypatch.setattr(evaluate, "compute_raws", lambda *a, **k: seen.append(match.BI_MODEL) or [])
    monkeypatch.setattr(evaluate, "tune_config", lambda raws, labels, base: (base, 0.5))
    monkeypatch.setattr(evaluate, "stage_scores", lambda raws, cfg: pd.DataFrame())
    monkeypatch.setattr(evaluate, "primary_metrics", lambda *a: (table, {}))
    monkeypatch.setattr(evaluate, "synthetic_check", lambda cfg: (None, None, {"pair_accuracy": 1}))
    gold = pd.DataFrame({"method": ["cross_encoder"], "accuracy": [0.9], "precision": [0.8]})
    monkeypatch.setattr(evaluate, "gold_check", lambda cfg: gold)
    original = match.BI_MODEL
    record = run_pipeline(("bi/x", "cross/y", "nli/z"), 1, 1)
    assert seen == ["bi/x", "bi/x"]
    assert match.BI_MODEL == original
    assert record["gold"] == [{"method": "cross_encoder", "accuracy": 0.9, "precision": 0.8}]
    assert record["models"] == {"bi_encoder": "bi/x", "cross_encoder": "cross/y", "nli": "nli/z"}
    monkeypatch.setattr(evaluate, "gold_check", lambda cfg: None)
    assert run_pipeline(("bi/x", "cross/y", "nli/z"), 1, 1)["gold"] is None


def test_skill_comparison_loads_from_its_record(tmp_path):
    from ats_analyzer.experiments import load_skill_comparison

    assert load_skill_comparison(tmp_path) == []
    rows = [{"method": "skill_list", "precision": 0.1, "recall": 0.2, "f1": 0.13}]
    save_experiment(tmp_path, "skill_extractors", {"skills": rows, "jobs": 3})
    assert load_skill_comparison(tmp_path) == rows


def test_ensemble_is_registered_in_round_3():
    from ats_analyzer.experiments import experiment_round

    assert "ensemble_modernbert" in EXPERIMENTS
    assert experiment_round("ensemble_modernbert") == 3
