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
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

FIT_LARGE = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
FIT_MODERNBERT = "tasksource/ModernBERT-large-nli"
NUM_LABELS = 3
FIT_ID2LABEL = {0: "No Fit", 1: "Potential Fit", 2: "Good Fit"}
PREDICT_TOKEN_BUDGET = 2 * 2048


@dataclass(frozen=True)
class TrainSettings:
    base: str = FIT_MODERNBERT
    epochs: int = 2
    lr: float = 1e-4
    batch: int = 1
    accum: int = 16
    max_length: int = 2048
    seed: int = 0
    val_frac: float = 0.2
    save_every: int = 40
    lora_rank: int = 16
    token_budget: int = 3072


def length_batches(
    lengths, per_step: int, token_budget: int, rng, chunk: int = 64
) -> list[np.ndarray]:
    lengths = np.asarray(lengths)
    order = rng.permutation(len(lengths))
    batches: list[np.ndarray] = []
    for start in range(0, len(order), chunk):
        part = order[start : start + chunk]
        part = part[np.argsort(-lengths[part], kind="stable")]
        current: list[int] = []
        longest = 0
        for j in part:
            size = int(lengths[j])
            if current and (
                len(current) >= per_step or max(longest, size) * (len(current) + 1) > token_budget
            ):
                batches.append(np.array(current, dtype=int))
                current, longest = [], 0
            current.append(int(j))
            longest = max(longest, size)
        if current:
            batches.append(np.array(current, dtype=int))
    return [batches[i] for i in rng.permutation(len(batches))]


def default_model_dir() -> Path:
    if "ATS_MODEL_DIR" in os.environ:
        return Path(os.environ["ATS_MODEL_DIR"])
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    return root / "cse354" / "fit-classifier-modernbert"


def job_disjoint_split(
    df: pd.DataFrame, val_frac: float = 0.2, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df["job"]))
    return df.iloc[train_idx], df.iloc[val_idx]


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


def predict_batch(max_length: int) -> int:
    return max(1, PREDICT_TOKEN_BUDGET // max_length)


def predict_probs(
    model, tok, resumes, jobs, max_length: int = 512, batch: int | None = None
) -> np.ndarray:
    import torch

    resumes, jobs = list(resumes), list(jobs)
    if not resumes:
        return np.zeros((0, NUM_LABELS))
    batch = batch or predict_batch(max_length)
    device = next(model.parameters()).device.type
    order = np.argsort([len(r) + len(j) for r, j in zip(resumes, jobs, strict=True)])
    out = np.zeros((len(resumes), NUM_LABELS))
    if device == "cuda":
        torch.cuda.empty_cache()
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
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def nli_row_order(id2label: dict) -> list[int] | None:
    names = {str(name).lower(): int(i) for i, name in id2label.items()}
    if len(names) != NUM_LABELS or not {"entailment", "neutral", "contradiction"} <= set(names):
        return None
    return [names["contradiction"], names["neutral"], names["entailment"]]


def warm_start_head(model, order: list[int]) -> None:
    import torch

    head = getattr(model, "classifier", None)
    if head is None or head.weight.shape[0] != NUM_LABELS:
        return
    with torch.no_grad():
        head.weight.copy_(head.weight[order].clone())
        if head.bias is not None:
            head.bias.copy_(head.bias[order].clone())


def _load_base(base: str, device: str):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    order = nli_row_order(AutoConfig.from_pretrained(base).id2label)
    model = AutoModelForSequenceClassification.from_pretrained(
        base,
        num_labels=NUM_LABELS,
        id2label=FIT_ID2LABEL,
        label2id={name: i for i, name in FIT_ID2LABEL.items()},
        ignore_mismatched_sizes=True,
        dtype=torch.float32,
    )
    if order:
        warm_start_head(model, order)
    return model.to(device), tok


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
    if device == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
                modules_to_save=["classifier"],
            ),
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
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
    lengths = [len(x) for x in enc["input_ids"]]
    start = time.time()
    losses = []
    for epoch in range(first_epoch, settings.epochs + 1):
        model.train()
        batches = length_batches(
            lengths, per_step, settings.token_budget, np.random.default_rng(settings.seed + epoch)
        )
        pending, done = 0, 0
        for n, idx in enumerate(batches, 1):
            pending += len(idx)
            if n <= skip:
                if pending >= per_step:
                    pending, done = 0, done + 1
                continue
            batch = tok.pad({k: [enc[k][j] for j in idx] for k in enc}, return_tensors="pt")
            batch = batch.to(device)
            with _autocast(device):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels[idx].to(device)) * len(idx) / per_step
            loss.backward()
            losses.append(loss.item() * per_step / len(idx))
            last = n == len(batches)
            if pending >= per_step or last:
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if torch.isfinite(norm):
                    opt.step()
                else:
                    record["skipped_steps"] += 1
                sched.step()
                opt.zero_grad()
                pending, done = 0, done + 1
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
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = _device()
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    if device == "cuda":
        model.to(torch.bfloat16)
    return model, AutoTokenizer.from_pretrained(path)
