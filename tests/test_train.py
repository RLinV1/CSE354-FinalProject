import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ats_analyzer.train import (
    FIT_MODERNBERT,
    TrainSettings,
    classifier_metrics,
    default_model_dir,
    job_disjoint_split,
    load_classifier,
    nli_row_order,
    predict_batch,
    predict_probs,
    train_classifier,
    warm_start_head,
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


def test_split_is_deterministic():
    a = job_disjoint_split(pairs(), val_frac=0.3, seed=1)[1]
    b = job_disjoint_split(pairs(), val_frac=0.3, seed=1)[1]
    assert list(a.index) == list(b.index)


def test_perfect_classifier_scores_one():
    labels = np.array([0, 1, 2, 0, 2])
    probs = np.eye(3)[labels]
    m = classifier_metrics(labels, probs)
    assert m == {"accuracy": 1.0, "macro_f1": 1.0, "roc_auc": 1.0, "spearman": 1.0}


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


def test_defaults_are_the_modernbert_lora_recipe(monkeypatch):
    monkeypatch.delenv("ATS_MODEL_DIR", raising=False)
    settings = TrainSettings()
    assert settings.base == FIT_MODERNBERT == "tasksource/ModernBERT-large-nli"
    assert (settings.epochs, settings.lr, settings.batch, settings.accum) == (2, 1e-4, 1, 16)
    assert (settings.max_length, settings.lora_rank, settings.save_every) == (2048, 16, 40)
    assert settings.val_frac == 0.2
    assert settings.token_budget == 3072
    assert default_model_dir().name == "fit-classifier-modernbert"


def test_length_batches_cover_every_pair_within_budget():
    from ats_analyzer.train import length_batches

    lengths = np.random.default_rng(3).integers(10, 900, size=300)
    out = length_batches(lengths, 16, 3072, np.random.default_rng(0))
    assert sorted(np.concatenate(out).tolist()) == list(range(300))
    for b in out:
        assert len(b) <= 16
        assert len(b) == 1 or lengths[b].max() * len(b) <= 3072
    assert len(out) < 300


def test_length_batches_are_deterministic_and_isolate_long_pairs():
    from ats_analyzer.train import length_batches

    lengths = [50] * 10 + [5000] + [60] * 10
    a = length_batches(lengths, 16, 3072, np.random.default_rng(1))
    b = length_batches(lengths, 16, 3072, np.random.default_rng(1))
    assert [x.tolist() for x in a] == [x.tolist() for x in b]
    assert [10] in [x.tolist() for x in a]
    assert sorted(np.concatenate(a).tolist()) == list(range(21))


def test_model_dir_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path))
    assert default_model_dir() == tmp_path


def test_prediction_batch_shrinks_as_inputs_grow():
    assert predict_batch(512) == 8
    assert predict_batch(2048) == 2
    assert predict_batch(32) == 128
    assert predict_batch(10**6) == 1


def test_nli_labels_map_onto_fit_labels():
    assert nli_row_order({0: "entailment", 1: "neutral", 2: "contradiction"}) == [2, 1, 0]
    assert nli_row_order({0: "contradiction", 1: "entailment", 2: "neutral"}) == [0, 2, 1]
    assert nli_row_order({0: "ENTAILMENT", 1: "Neutral", 2: "Contradiction"}) == [2, 1, 0]
    assert nli_row_order({0: "entailment", 1: "not_entailment"}) is None
    assert nli_row_order({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}) is None


def test_warm_start_permutes_the_classifier_head():
    import torch

    head = torch.nn.Linear(2, 3)
    head.weight.data = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    head.bias.data = torch.tensor([10.0, 11.0, 12.0])
    model = SimpleNamespace(classifier=head)
    order = nli_row_order({0: "contradiction", 1: "neutral", 2: "entailment"})
    warm_start_head(model, order)
    assert head.weight[:, 0].tolist() == [0.0, 1.0, 2.0]
    model = SimpleNamespace(classifier=head)
    warm_start_head(model, nli_row_order({0: "entailment", 1: "neutral", 2: "contradiction"}))
    assert head.weight[:, 0].tolist() == [2.0, 1.0, 0.0]
    assert head.bias.tolist() == [12.0, 11.0, 10.0]


def test_warm_start_leaves_other_heads_alone():
    import torch

    head = torch.nn.Linear(2, 1)
    before = head.weight.clone()
    warm_start_head(SimpleNamespace(classifier=head), [2, 1, 0])
    warm_start_head(SimpleNamespace(), [2, 1, 0])
    assert torch.equal(head.weight, before)


def test_predict_probs_uses_the_length_scaled_batch():
    import torch

    class Enc(dict):
        def to(self, device):
            return self

    class Tok:
        sizes = []

        def __call__(self, jobs, resumes, **kwargs):
            Tok.sizes.append((len(jobs), kwargs["max_length"]))
            return Enc(n=len(jobs))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Linear(1, 1)

        def forward(self, n):
            return SimpleNamespace(logits=torch.zeros(n, 3))

    texts = [f"text {i}" for i in range(20)]
    probs = predict_probs(Model(), Tok(), texts, texts, max_length=2048)
    assert probs.shape == (20, 3)
    assert Tok.sizes == [(predict_batch(2048), 2048)] * 10
    Tok.sizes.clear()
    predict_probs(Model(), Tok(), texts, texts, max_length=512)
    short = predict_batch(512)
    assert Tok.sizes == [(short, 512), (short, 512), (20 - 2 * short, 512)]
    Tok.sizes.clear()
    predict_probs(Model(), Tok(), texts, texts, max_length=2048, batch=5)
    assert Tok.sizes == [(5, 2048)] * 4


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
