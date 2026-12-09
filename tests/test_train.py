import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ats_analyzer.train import (
    FIT_LARGE,
    TrainSettings,
    classifier_metrics,
    default_model_dir,
    held_out_resumes,
    job_disjoint_split,
    load_classifier,
    predict_probs,
    resume_disjoint_split,
    train_classifier,
)

TINY = "hf-internal-testing/tiny-random-BertForSequenceClassification"


def pairs(n_jobs: int = 10, per_job: int = 4) -> pd.DataFrame:
    rows = [
        {"resume": f"resume {j} {i} python", "job": f"job {j}", "label": (i + j) % 3}
        for j in range(n_jobs)
        for i in range(per_job)
    ]
    return pd.DataFrame(rows)


def test_split_keeps_jobs_apart():
    train, val = job_disjoint_split(pairs(), val_frac=0.3, seed=0)
    assert not set(train["job"]) & set(val["job"])
    assert len(train) + len(val) == 40
    assert 8 <= len(val) <= 16


def overlapping_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    def frame(n: int, job: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "resume": [f"r{i % 20}" for i in range(n)],
                "job": [f"{job}{i % 7}" for i in range(n)],
                "label": [i % 3 for i in range(n)],
            }
        )

    return frame(200, "train job "), frame(80, "test job ")


def test_resume_disjoint_split_shares_no_resume_and_no_practice_job():
    train, test = overlapping_splits()
    training, practice, held = resume_disjoint_split(train, test, 0.25, 0.15, 0.3, seed=0)
    a, b, c = (set(d["resume"]) for d in (training, practice, held))
    assert not a & b and not a & c and not b & c
    assert len(practice) > 0 and len(training) > len(practice)
    assert not set(training["job"]) & set(practice["job"])
    assert set(held["job"]) <= set(test["job"])
    assert len(held) == test["resume"].isin(c).sum()
    assert len(training) + len(practice) < (~train["resume"].isin(c)).sum()


def test_held_out_resumes_match_the_test_part():
    train, test = overlapping_splits()
    held = held_out_resumes(train, test, 0.25, seed=0)
    _, _, test_part = resume_disjoint_split(train, test, 0.25, 0.15, 0.3, seed=0)
    pd.testing.assert_frame_equal(test_part, test[test["resume"].isin(held)])


def test_resume_disjoint_split_is_deterministic():
    train, test = overlapping_splits()
    first = resume_disjoint_split(train, test, 0.25, 0.15, 0.3, seed=3)
    second = resume_disjoint_split(train, test, 0.25, 0.15, 0.3, seed=3)
    for x, y in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(x, y)


def test_split_is_deterministic():
    a = job_disjoint_split(pairs(), val_frac=0.3, seed=1)[1]
    b = job_disjoint_split(pairs(), val_frac=0.3, seed=1)[1]
    assert list(a.index) == list(b.index)


def test_perfect_classifier_scores_one():
    labels = np.array([0, 1, 2, 0, 2])
    probs = np.eye(3)[labels]
    m = classifier_metrics(labels, probs)
    assert m == {
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "roc_auc": 1.0,
        "spearman": 1.0,
    }


def test_metrics_use_argmax_and_expected_score():
    labels = np.array([0, 2, 1, 2])
    probs = np.array([[0.6, 0.3, 0.1], [0.5, 0.1, 0.4], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
    m = classifier_metrics(labels, probs)
    assert m["accuracy"] == 0.75
    assert m["roc_auc"] == 1.0


@pytest.mark.models
def test_tiny_training_saves_best_epoch_and_predicts(tmp_path):
    train, val = job_disjoint_split(pairs(), val_frac=0.3, seed=0)
    settings = TrainSettings(base=TINY, epochs=2, batch=8, max_length=32, lora_rank=0)
    result = train_classifier(settings, train, val, tmp_path, log=lambda *_: None)
    saved = json.loads((tmp_path / "training.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in saved["history"]] == [1, 2]
    assert saved["best_epoch"] == result["best_epoch"]
    assert saved["settings"]["base"] == TINY
    model, tok = load_classifier(tmp_path)
    probs = predict_probs(model, tok, ["python dev"], ["job 1"], max_length=32)
    assert probs.shape == (1, 3)
    assert abs(probs.sum() - 1) < 1e-4


@pytest.mark.models
def test_lora_training_saves_a_plain_model(tmp_path):
    train, val = job_disjoint_split(pairs(), val_frac=0.3, seed=0)
    settings = TrainSettings(base=TINY, epochs=1, batch=8, max_length=32, lr=1e-3, lora_rank=4)
    record = train_classifier(settings, train, val, tmp_path, log=lambda *_: None)
    assert record["trainable_parameters"] < record["total_parameters"]
    assert (tmp_path / "config.json").exists()
    assert not (tmp_path / "adapter_config.json").exists()
    model, tok = load_classifier(tmp_path)
    assert not any("lora" in name for name, _ in model.named_parameters())
    assert predict_probs(model, tok, ["python dev"], ["job 1"], max_length=32).shape == (1, 3)


def test_defaults_are_the_large_lora_recipe(monkeypatch):
    monkeypatch.delenv("ATS_MODEL_DIR", raising=False)
    settings = TrainSettings()
    assert (settings.base, settings.lora_rank, settings.epochs, settings.val_frac) == (
        FIT_LARGE,
        16,
        3,
        0.2,
    )
    models = Path(__file__).parents[1] / "models"
    assert default_model_dir() == models / "fit-bge-reranker-no-overlap"


def test_missing_classifier_loads_as_none(tmp_path):
    assert load_classifier(tmp_path / "nothing") is None


@pytest.mark.models
def test_interrupted_training_resumes_mid_epoch(tmp_path):
    train, val = job_disjoint_split(pairs(), val_frac=0.3, seed=0)
    settings = TrainSettings(
        base=TINY, epochs=2, batch=4, accum=1, max_length=32, save_every=1, lora_rank=0
    )

    def crash(message):
        if message.startswith("epoch 2 step"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_classifier(settings, train, val, tmp_path, log=crash)
    assert (tmp_path / "resume.pt").exists()
    seen = []
    result = train_classifier(settings, train, val, tmp_path, log=seen.append)
    assert seen[0].startswith("resuming at epoch 2")
    assert not any(m.startswith("epoch 1:") for m in seen)
    assert [h["epoch"] for h in result["history"]] == [1, 2]
    assert not (tmp_path / "resume.pt").exists()


@pytest.mark.models
def test_a_nan_loss_skips_the_update_instead_of_ruining_the_weights(tmp_path, monkeypatch):
    import torch

    real = torch.nn.CrossEntropyLoss
    calls = []

    class SometimesNan(real):
        def forward(self, logits, target):
            calls.append(1)
            loss = super().forward(logits, target)
            return loss * float("nan") if len(calls) == 2 else loss

    monkeypatch.setattr(torch.nn, "CrossEntropyLoss", SometimesNan)
    train, val = job_disjoint_split(pairs(), val_frac=0.3, seed=0)
    settings = TrainSettings(base=TINY, epochs=1, batch=4, accum=1, max_length=32, lora_rank=0)
    record = train_classifier(settings, train, val, tmp_path, log=lambda *_: None)
    assert record["skipped_steps"] == 1
    model, _ = load_classifier(tmp_path)
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.models
def test_a_float16_base_still_trains_without_skipping(tmp_path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    base = tmp_path / "half"
    AutoModelForSequenceClassification.from_pretrained(TINY).half().save_pretrained(base)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(base)
    train, val = job_disjoint_split(pairs(), val_frac=0.3, seed=0)
    for rank in (0, 4):
        out = tmp_path / f"rank{rank}"
        settings = TrainSettings(
            base=str(base), epochs=1, batch=4, accum=1, max_length=32, lr=1e-3, lora_rank=rank
        )
        record = train_classifier(settings, train, val, out, log=lambda *_: None)
        assert record["skipped_steps"] == 0


def test_a_float16_checkpoint_loads_in_float32(tmp_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from ats_analyzer.train import _load_base

    AutoModelForSequenceClassification.from_pretrained(TINY).half().save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(tmp_path)
    model, _ = _load_base(str(tmp_path), "cpu")
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_an_nli_head_starts_with_good_fit_as_entailment(tmp_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from ats_analyzer.train import _load_base

    nli = {0: "entailment", 1: "neutral", 2: "contradiction"}
    source = AutoModelForSequenceClassification.from_pretrained(
        TINY,
        num_labels=3,
        id2label=nli,
        label2id={v: k for k, v in nli.items()},
        ignore_mismatched_sizes=True,
    )
    source.save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(tmp_path)
    model, _ = _load_base(str(tmp_path), "cpu")
    torch.testing.assert_close(model.classifier.weight, source.classifier.weight[[2, 1, 0]])
    torch.testing.assert_close(model.classifier.bias, source.classifier.bias[[2, 1, 0]])


def test_app_pipeline_runs_the_experiment_1_models():
    from ats_analyzer import match
    from ats_analyzer.experiments import MINILM_BI, MINILM_CROSS

    assert (match.BI_MODEL, match.CROSS_MODEL) == (MINILM_BI, MINILM_CROSS)


def test_classifier_metrics_report_macro_precision_and_recall():
    from ats_analyzer.train import classifier_metrics

    probs = np.eye(3)[[0, 0, 1, 2]]
    out = classifier_metrics([0, 1, 1, 2], probs)
    assert out["precision"] == pytest.approx(round((0.5 + 1 + 1) / 3, 4))
    assert out["recall"] == pytest.approx(round((1 + 0.5 + 1) / 3, 4))
