import copy
import json
import os
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

FIT_LARGE = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
NUM_LABELS = 3


@dataclass(frozen=True)
class TrainSettings:
    base: str = FIT_LARGE
    epochs: int = 3
    lr: float = 1e-4
    batch: int = 4
    accum: int = 4
    max_length: int = 512
    seed: int = 0
    val_frac: float = 0.2
    save_every: int = 40
    lora_rank: int = 16


def default_model_dir() -> Path:
    if "ATS_MODEL_DIR" in os.environ:
        return Path(os.environ["ATS_MODEL_DIR"])
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    return root / "cse354" / "fit-classifier-large-no-overlap"


def job_disjoint_split(
    df: pd.DataFrame, val_frac: float = 0.2, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["job"]))
    return df.iloc[train_idx], df.iloc[val_idx]


def _shuffled(values, rng) -> np.ndarray:
    values = np.array(sorted(set(values)), dtype=object)
    rng.shuffle(values)
    return values


def held_out_resumes(
    train: pd.DataFrame, test: pd.DataFrame, test_frac: float = 0.25, seed: int = 0
) -> set[str]:
    resumes = _shuffled([*train["resume"], *test["resume"]], np.random.default_rng(seed))
    return set(resumes[: int(test_frac * len(resumes))])


def resume_disjoint_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_frac: float = 0.25,
    practice_frac: float = 0.2,
    practice_job_frac: float = 0.25,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    resumes = _shuffled([*train["resume"], *test["resume"]], rng)
    jobs = _shuffled(train["job"], rng)
    n_test, n_practice = int(test_frac * len(resumes)), int(practice_frac * len(resumes))
    held = set(resumes[:n_test])
    practice = set(resumes[n_test : n_test + n_practice])
    practice_jobs = set(jobs[: int(practice_job_frac * len(jobs))])
    rest = train[~train["resume"].isin(held)]
    by_resume, by_job = rest["resume"].isin(practice), rest["job"].isin(practice_jobs)
    return rest[~by_resume & ~by_job], rest[by_resume & by_job], test[test["resume"].isin(held)]


def classifier_metrics(labels, probs) -> dict[str, float]:
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    predicted = probs.argmax(1)
    expected = probs[:, 1] + 2 * probs[:, 2]
    extremes = np.isin(labels, (0, 2))
    both = extremes.any() and len(set(labels[extremes])) == 2
    return {
        "accuracy": round(float((predicted == labels).mean()), 4),
        "macro_f1": round(float(f1_score(labels, predicted, average="macro", zero_division=0)), 4),
        "precision": round(
            float(precision_score(labels, predicted, average="macro", zero_division=0)), 4
        ),
        "recall": round(
            float(recall_score(labels, predicted, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(labels[extremes] == 2, probs[extremes, 2])), 4)
        if both
        else float("nan"),
        "spearman": round(float(spearmanr(expected, labels).statistic), 4)
        if np.ptp(expected) and np.ptp(labels)
        else float("nan"),
    }


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _autocast(device: str):
    import torch

    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def predict_probs(model, tok, resumes, jobs, max_length: int = 512, batch: int = 32) -> np.ndarray:
    import torch

    resumes, jobs = list(resumes), list(jobs)
    if not resumes:
        return np.zeros((0, NUM_LABELS))
    device = next(model.parameters()).device.type
    order = np.argsort([len(r) + len(j) for r, j in zip(resumes, jobs, strict=True)])
    out = np.zeros((len(resumes), NUM_LABELS))
    model.eval()
    with torch.no_grad(), _autocast(device):
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            enc = tok(
                [jobs[j] for j in idx],
                [resumes[j] for j in idx],
                truncation="longest_first",
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            out[idx] = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
    return out


NLI_ORDER = ("contradiction", "neutral", "entailment")


def _load_base(base: str, device: str):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    source = {str(k).lower(): v for k, v in AutoConfig.from_pretrained(base).label2id.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        num_labels=NUM_LABELS,
        id2label={0: "No Fit", 1: "Potential Fit", 2: "Good Fit"},
        label2id={"No Fit": 0, "Potential Fit": 1, "Good Fit": 2},
        ignore_mismatched_sizes=True,
        dtype=torch.float32,
    ).to(device)
    if set(NLI_ORDER) <= source.keys():
        rows = [source[name] for name in NLI_ORDER]
        head = model.classifier
        head.weight.data = head.weight.data[rows].clone()
        head.bias.data = head.bias.data[rows].clone()
    return model, tok


def train_classifier(
    settings: TrainSettings,
    train: pd.DataFrame,
    val: pd.DataFrame,
    out_dir: Path,
    log=print,
) -> dict:
    import torch

    torch.manual_seed(settings.seed)
    device = _device()
    model, tok = _load_base(settings.base, device)
    if settings.lora_rank:
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="SEQ_CLS",
                r=settings.lora_rank,
                lora_alpha=2 * settings.lora_rank,
                lora_dropout=0.1,
                target_modules="all-linear",
            ),
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    if settings.accum > 1 and device == "cuda":
        model.activation_checkpointing_enable()
    enc = tok(
        list(train["job"]),
        list(train["resume"]),
        truncation="longest_first",
        max_length=settings.max_length,
    )
    labels = torch.tensor(train["label"].to_numpy())
    counts = np.bincount(train["label"], minlength=NUM_LABELS).clip(min=1)
    weight = torch.tensor(len(train) / (NUM_LABELS * counts), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(trainable, lr=settings.lr, weight_decay=0.01)
    per_step = settings.batch * settings.accum
    steps = max(1, settings.epochs * -(-len(train) // per_step))
    warmup = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (steps - s) / max(1, steps - warmup))
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "settings": asdict(settings),
        "train_pairs": len(train),
        "val_pairs": len(val),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "history": [],
        "best_epoch": None,
        "skipped_steps": 0,
    }
    best, first_epoch, skip = -1.0, 1, 0
    state_path = out_dir / "resume.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["record"]["settings"] == record["settings"]:
            model.load_state_dict(state["model"], strict=False)
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            record, best = state["record"], state["best"]
            first_epoch, skip = state["epoch"], state["batches"]
            log(f"resuming at epoch {first_epoch}, batch {skip}")

    def save_state(epoch: int, batches: int) -> None:
        tmp = state_path.with_suffix(".tmp")
        torch.save(
            {
                "model": {k: v for k, v in model.state_dict().items() if k in trainable_names},
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "record": record,
                "best": best,
                "epoch": epoch,
                "batches": batches,
            },
            tmp,
        )
        tmp.replace(state_path)

    epoch_steps = -(-len(train) // per_step)
    start = time.time()
    losses = []
    for epoch in range(first_epoch, settings.epochs + 1):
        model.train()
        order = np.random.default_rng(settings.seed + epoch).permutation(len(train))
        for n, i in enumerate(range(0, len(order), settings.batch), 1):
            if n <= skip:
                continue
            idx = order[i : i + settings.batch]
            batch = tok.pad({k: [enc[k][j] for j in idx] for k in enc}, return_tensors="pt")
            batch = batch.to(device)
            with _autocast(device):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels[idx].to(device)) / settings.accum
            loss.backward()
            losses.append(loss.item() * settings.accum)
            last = i + settings.batch >= len(order)
            if n % settings.accum == 0 or last:
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if torch.isfinite(norm):
                    opt.step()
                else:
                    record["skipped_steps"] += 1
                sched.step()
                opt.zero_grad()
                done = -(-n // settings.accum)
                if done % settings.save_every == 0 and not last:
                    save_state(epoch, n)
                    log(
                        f"epoch {epoch} step {done}/{epoch_steps} "
                        f"loss {np.mean(losses):.4f} skipped {record['skipped_steps']} "
                        f"({round(time.time() - start)}s, checkpoint saved)"
                    )
                    losses = []
        skip = 0
        probs = predict_probs(model, tok, val["resume"], val["job"], settings.max_length)
        metrics = classifier_metrics(val["label"], probs)
        record["history"].append({"epoch": epoch, "seconds": round(time.time() - start), **metrics})
        log(f"epoch {epoch}: validation {metrics}")
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            record["best_epoch"] = epoch
            plain = copy.deepcopy(model).merge_and_unload() if settings.lora_rank else model
            plain.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            del plain
        (out_dir / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        save_state(epoch + 1, 0)
    state_path.unlink(missing_ok=True)
    load_classifier.cache_clear()
    return record


@lru_cache(maxsize=2)
def load_classifier(path: Path | None = None):
    path = Path(path) if path is not None else default_model_dir()
    if not (path / "config.json").exists():
        return None
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = _device()
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    if device == "cuda":
        model.half()
    return model, AutoTokenizer.from_pretrained(path)
