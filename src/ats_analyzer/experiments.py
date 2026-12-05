import json
import re
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import SYNTHETIC_DIR
from .report import FIT_LABELS
from .train import (
    FIT_LARGE,
    TrainSettings,
    classifier_metrics,
    default_model_dir,
    job_disjoint_split,
    load_classifier,
    predict_probs,
    train_classifier,
)

EXPERIMENTS_DIR = Path("results") / "experiments"
EXPERIMENTS = {
    "resume_lookup": (
        "Shortcut: guess from the resume alone",
        "Never reads the job. Gives each resume the answer it usually got in training,"
        " to see how much the answers depend on the resume.",
    ),
    "tfidf_resume": (
        "Word-count model, resume only",
        "Learns which resume words go with each answer. Never sees the job.",
    ),
    "tfidf_both": (
        "Word-count model, resume and job",
        "The same word-count model, but it also reads the job description.",
    ),
    "stacked_scores": (
        "Our pipeline with learned weights",
        "Keeps our pipeline's checks but learns how much each one should count,"
        " instead of using fixed weights.",
    ),
    "finetune_deberta": (
        "Earlier: AI model trained on our data (DeBERTa-v3-base, 184M parameters)",
        "A larger language model, already good at telling whether one text backs up another,"
        " taught to pick the answer. The app uses this one.",
    ),
    "finetune_deberta_large": (
        "Large AI model trained on our data (DeBERTa-v3-large, 435M parameters)",
        "A strong model that fits an 8 GB GPU, trained with LoRA:"
        " small add-on layers are trained while the original model stays frozen.",
    ),
    "pipeline_minilm": (
        "Earlier: our pipeline with small models (MiniLM)",
        "The original pipeline: small, fast models for finding, ranking, and checking evidence.",
    ),
    "pipeline_large": (
        "Our pipeline with large models (BGE + DeBERTa-v3-large)",
        "The same pipeline with large finder, ranker, and evidence-checking models that fit"
        " an 8 GB GPU.",
    ),
    "finetune_minilm": (
        "Small AI model trained on our data (MiniLM re-ranker, 22M parameters)",
        "The small search re-ranker fully fine-tuned on the fit labels,"
        " to see how much model size matters.",
    ),
    "finetune_jobbert": (
        "Job-ad AI model trained on our data (JobBERT, 110M parameters)",
        "A BERT model pretrained on job postings, fully fine-tuned on the fit labels,"
        " to see whether knowing job-ad language helps.",
    ),
    "finetune_bge_reranker": (
        "Large search re-ranker trained on our data (BGE-reranker-v2-m3, 568M parameters)",
        "The pipeline's step-3 model fine-tuned on the fit labels with LoRA, to compare a search"
        " model with an NLI model of similar size.",
    ),
    "screen_large": (
        "Pipeline sample: current models (BGE-large, BGE-reranker, DeBERTa-v3-large)",
        "The current pipeline on the same 400 test pairs as the model swaps below.",
    ),
    "screen_bi_minilm": (
        "Pipeline sample: step 2 with MiniLM instead of BGE-large",
        "Changes only the model that finds candidate lines.",
    ),
    "screen_bi_mpnet": (
        "Pipeline sample: step 2 with MPNet instead of BGE-large",
        "Changes only the model that finds candidate lines, to a mid-size SBERT model.",
    ),
    "screen_bi_mxbai": (
        "Pipeline sample: step 2 with mxbai-embed-large instead of BGE-large",
        "Changes only the model that finds candidate lines, to another large embedding model.",
    ),
    "screen_cross_mxbai": (
        "Pipeline sample: step 3 with the mxbai re-ranker instead of BGE",
        "Changes only the model that re-ranks candidate lines, to a DeBERTa-v3-large re-ranker.",
    ),
    "screen_cross_minilm": (
        "Pipeline sample: step 3 with the MiniLM re-ranker instead of BGE",
        "Changes only the model that re-ranks candidate lines.",
    ),
    "screen_nli_minilm": (
        "Pipeline sample: step 4 with MiniLM NLI instead of DeBERTa-v3-large",
        "Changes only the evidence checker, to the smallest one.",
    ),
    "screen_nli_deberta_base": (
        "Pipeline sample: step 4 with DeBERTa-v3-base NLI instead of large",
        "Changes only the evidence checker, to the mid-size one.",
    ),
    "screen_bge_large": (
        "Pipeline sample: baseline (BGE-large with query prefix, BGE-reranker, DeBERTa-v3-large)",
        "The reference for Experiment 3's model swaps: BGE-large now gets the query prefix it was"
        " trained to expect. Same 400 test pairs as the swaps below.",
    ),
    "screen_bi_qwen3": (
        "Pipeline sample: step 2 with Qwen3-Embedding-0.6B instead of BGE-large",
        "Changes only the model that finds candidate lines, to an embedding model that reads a"
        " task instruction.",
    ),
    "screen_cross_qwen3": (
        "Pipeline sample: step 3 with the Qwen3 re-ranker instead of BGE",
        "Changes only the model that re-ranks candidate lines, to a 0.6B re-ranker that reads a"
        " task instruction.",
    ),
    "screen_nli_zeroshot": (
        "Pipeline sample: step 4 with the zero-shot DeBERTa-v3-large checker",
        "Changes only the evidence checker, to a model trained for yes/no entailment on many"
        " tasks.",
    ),
    "pipeline_8gb": (
        "Our pipeline with the 8 GB model set (all test pairs)",
        "The models picked by Experiment 3's screening, with thresholds and the evidence window"
        " tuned on training data, scored on every test pair.",
    ),
    "finetune_modernbert_nli": (
        "Largest AI model trained on our data (ModernBERT-large NLI, 395M parameters)",
        "ModernBERT-large, already trained on NLI, taught the fit answer with LoRA. It reads up to"
        " 2,048 tokens per pair instead of 512, so most resumes are seen whole.",
    ),
    "ensemble_modernbert": (
        "Largest AI model plus the simpler models, blended",
        "Learns on the validation pairs how much to trust ModernBERT, the word-count models,"
        " the resume shortcut, and our pipeline's checks, then scores the test pairs.",
    ),
    "skill_extractors": (
        "Skill finding: our skill list vs two job-ad skill models",
        "Compares step 1's skill list with JobBERT and ESCOXLM-R skill extractors on job.csv.",
    ),
    "nli_deberta": (
        "Earlier: our pipeline with a bigger evidence checker (DeBERTa-v3-base)",
        "Swaps the small evidence-checking model for a bigger one,"
        " to see if fewer proven skills get marked partial.",
    ),
}
JOB_BLIND = frozenset({"resume_lookup", "tfidf_resume"})
ROUND_3 = frozenset(
    {
        "screen_bge_large",
        "screen_bi_qwen3",
        "screen_cross_qwen3",
        "screen_nli_zeroshot",
        "pipeline_8gb",
        "finetune_modernbert_nli",
        "ensemble_modernbert",
    }
)


def experiment_round(name: str) -> int:
    if name in ROUND_3:
        return 3
    return 2 if name in {*FINETUNES, *PIPELINES, "skill_extractors"} else 1


def save_experiment(out_dir: Path, name: str, record: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    title, why = EXPERIMENTS.get(name, (name, ""))
    full = {
        "name": name,
        "title": title,
        "why": why,
        "date": date.today().isoformat(),
        "job_blind": name in JOB_BLIND,
        **record,
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(full, indent=2, default=float), encoding="utf-8")
    return path


def _records(folder: Path) -> list[dict]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def load_experiments(folder: Path = EXPERIMENTS_DIR) -> pd.DataFrame:
    rows = []
    for rec in _records(folder):
        synthetic = rec.get("synthetic", {})
        shuffled = rec.get("shuffled_jobs", {})
        settings = rec.get("training", {}).get("settings", {})
        saved = (rec.get("title", rec["name"]), rec.get("why", ""))
        title, why = EXPERIMENTS.get(rec["name"], saved)
        rows.append(
            {
                "name": rec["name"],
                "title": title,
                "why": why,
                "job_blind": bool(rec.get("job_blind", rec["name"] in JOB_BLIND)),
                **rec.get("test", {}),
                "shuffled_macro_f1": shuffled.get("macro_f1"),
                "shuffled_roc_auc": shuffled.get("roc_auc"),
                "synthetic_pair_accuracy": synthetic.get("pair_accuracy"),
                "synthetic_requirement_accuracy": synthetic.get("requirement_accuracy"),
                "date": rec.get("date"),
                "base_model": settings.get("base"),
                "lora_rank": settings.get("lora_rank"),
                "round": experiment_round(rec["name"]),
            }
        )
    return pd.DataFrame(rows)


def load_skill_comparison(folder: Path = EXPERIMENTS_DIR) -> list[dict]:
    path = Path(folder) / "skill_extractors.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("skills", [])


def load_histories(folder: Path = EXPERIMENTS_DIR) -> pd.DataFrame:
    rows = [
        {"name": rec["name"], **h}
        for rec in _records(folder)
        for h in rec.get("training", {}).get("history", [])
    ]
    return pd.DataFrame(rows)


def resume_lookup_probs(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    prior = np.bincount(train["label"], minlength=3) / len(train)
    counts = pd.crosstab(train["resume"], train["label"]).reindex(columns=range(3), fill_value=0)
    dist = counts.div(counts.sum(axis=1), axis=0)
    return np.array([dist.loc[r].to_numpy() if r in dist.index else prior for r in test["resume"]])


def shuffled_jobs(test: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    original = test["job"].to_numpy()
    jobs = original[rng.permutation(len(original))]
    for i in np.flatnonzero(jobs == original):
        options = np.flatnonzero((jobs != original[i]) & (original != jobs[i]))
        if len(options):
            j = rng.choice(options)
            jobs[i], jobs[j] = jobs[j], jobs[i]
    return test.assign(job=jobs)


def synthetic_classifier(predict, root: Path = SYNTHETIC_DIR) -> tuple[pd.DataFrame, float]:
    labels = pd.read_csv(root / "labels.csv")
    resumes = [(root / "resumes" / r).read_text(encoding="utf-8") for r in labels["resume"]]
    jobs = [(root / "jobs" / j).read_text(encoding="utf-8") for j in labels["job"]]
    probs = np.asarray(predict(resumes, jobs))
    rows = labels.assign(
        predicted_label=[FIT_LABELS[i] for i in probs.argmax(1)],
        p_good=probs[:, 2].round(3),
    )
    rows["correct"] = rows["expected_label"] == rows["predicted_label"]
    return rows, float(rows["correct"].mean())


def _splits():
    from .data import load_fit_pairs

    return load_fit_pairs("train"), load_fit_pairs("test")


def _fit_tfidf(columns: list[str], train: pd.DataFrame):
    """Fit TF-IDF + LogReg on `train`; return a function mapping pairs to probabilities."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vecs = {
        c: TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(
            train[c]
        )
        for c in columns
    }
    model = LogisticRegression(max_iter=2000, C=4, class_weight="balanced")
    model.fit(hstack([vecs[c].transform(train[c]) for c in columns]), train["label"])

    def probs(pairs: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(hstack([vecs[c].transform(pairs[c]) for c in columns]))

    return probs


def _tfidf(columns: list[str]) -> dict:
    train, test = _splits()
    probs = _fit_tfidf(columns, train)

    def score(pairs: pd.DataFrame) -> dict:
        return classifier_metrics(pairs["label"], probs(pairs))

    return {"test": score(test), "shuffled_jobs": score(shuffled_jobs(test)), "columns": columns}


def run_resume_lookup() -> dict:
    train, test = _splits()
    return {
        "test": classifier_metrics(test["label"], resume_lookup_probs(train, test)),
        "shuffled_jobs": classifier_metrics(
            test["label"], resume_lookup_probs(train, shuffled_jobs(test))
        ),
    }


def _stage_features(raws, pairs: pd.DataFrame, cfg) -> pd.DataFrame:
    from .report import build_report

    rows = []
    for raw, resume, job in zip(raws, pairs["resume"], pairs["job"], strict=True):
        report = build_report(raw, cfg)
        n = max(1, sum(report["counts"].values()))
        rows.append(
            {
                **report["stage_scores"],
                **{f"share_{k}": v / n for k, v in report["counts"].items()},
                "requirements": n,
                "resume_words": np.log1p(len(resume.split())),
                "job_words": np.log1p(len(job.split())),
            }
        )
    return pd.DataFrame(rows).fillna(0)


def run_stacked_scores(cache: Path = Path("results") / "cache") -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .data import load_fit_pairs
    from .evaluate import compute_raws
    from .match import model_tag
    from .report import Config

    cache = cache / model_tag()
    train = load_fit_pairs("train", sample=1000, seed=0)
    test = load_fit_pairs("test")
    cfg = Config.load()
    x_train = _stage_features(compute_raws(train, cache / "train_1000_0.pkl"), train, cfg)
    x_test = _stage_features(compute_raws(test, cache / f"test_{len(test)}_0.pkl"), test, cfg)
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    )
    probs = model.fit(x_train, train["label"]).predict_proba(x_test)
    return {"test": classifier_metrics(test["label"], probs), "features": list(x_train.columns)}


PREDICTIONS_DIR = Path("results") / "predictions"
MODERNBERT_REFERENCE = {"macro_f1": 0.4557, "roc_auc": 0.664, "spearman": 0.388}
ENSEMBLE_C = (0.01, 0.1, 1, 10)
ENSEMBLE_SETS = {
    "modernbert_only": ("modernbert",),
    "modernbert+tfidf": ("modernbert", "tfidf_resume", "tfidf_both"),
    "modernbert+tfidf+lookup": ("modernbert", "tfidf_resume", "tfidf_both", "lookup"),
    "all": ("modernbert", "tfidf_resume", "tfidf_both", "lookup", "pipeline"),
    "no_modernbert": ("tfidf_resume", "tfidf_both", "lookup", "pipeline"),
}


def expected_score(probs) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    return probs[:, 1] + 2 * probs[:, 2]


def write_predictions(path: Path, pairs: pd.DataFrame, probs, pred=None) -> Path:
    """One row per pair: enough to recompute every reported test metric and bootstrap them."""
    import hashlib

    probs = np.asarray(probs, dtype=float)
    frame = pd.DataFrame(
        {
            "row": np.arange(len(pairs)),
            "job_key": [hashlib.sha1(j.encode("utf-8")).hexdigest()[:12] for j in pairs["job"]],
            "label": pairs["label"].to_numpy(int),
            "pred": probs.argmax(1) if pred is None else np.asarray(pred, dtype=int),
            "roc_score": probs[:, 2],
            "rank_score": expected_score(probs),
        }
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _cached_modernbert_probs(path: Path, pairs: pd.DataFrame) -> np.ndarray:
    if path.exists():
        cached = np.load(path)
        if cached.shape == (len(pairs), 3):
            return cached
    model, tok = load_classifier(default_model_dir()) or (None, None)
    if model is None:
        raise FileNotFoundError(f"no trained classifier in {default_model_dir()}")
    probs = predict_probs(model, tok, pairs["resume"], pairs["job"], TrainSettings().max_length)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, probs)
    return probs


def _log_probs(probs) -> np.ndarray:
    return np.log(np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0))


def _combiner(c: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    )


def fit_combiner(x_val, y_val, groups, x_test, grid=ENSEMBLE_C, seed: int = 0) -> dict:
    """Choose C by grouped 5-fold CV on val (macro-F1), refit on all of val, score test."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    folds = list(
        StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x_val, y_val, groups)
    )
    best = None
    for c in grid:
        oof = np.zeros((len(y_val), 3))
        for tr, te in folds:
            oof[te] = _combiner(c).fit(x_val[tr], y_val[tr]).predict_proba(x_val[te])
        f1 = float(f1_score(y_val, oof.argmax(1), average="macro", zero_division=0))
        if best is None or f1 > best[0]:
            best = (f1, c, oof)
    cv_f1, c, oof = best
    test_probs = _combiner(c).fit(x_val, y_val).predict_proba(x_test)
    return {"C": c, "cv_macro_f1": cv_f1, "oof_probs": oof, "test_probs": test_probs}


def _with_cuts(labels, probs, cuts) -> tuple[dict, np.ndarray]:
    from sklearn.metrics import f1_score

    from .evaluate import apply_cuts

    pred = apply_cuts(expected_score(probs), cuts)
    metrics = classifier_metrics(labels, probs)
    metrics["accuracy"] = round(float((pred == np.asarray(labels)).mean()), 4)
    metrics["macro_f1"] = round(float(f1_score(labels, pred, average="macro", zero_division=0)), 4)
    return metrics, pred


def run_ensemble_modernbert(
    cache: Path = Path("results") / "cache", pred_dir: Path = PREDICTIONS_DIR
) -> dict:
    from .evaluate import compute_raws, select_cuts
    from .match import model_tag
    from .report import Config

    train_all, test = _splits()
    train, val = job_disjoint_split(train_all, TrainSettings().val_frac, TrainSettings().seed)
    y_val, y_test = val["label"].to_numpy(int), test["label"].to_numpy(int)

    mb_val = _cached_modernbert_probs(cache / "modernbert" / "val_probs.npy", val)
    mb_test = _cached_modernbert_probs(cache / "modernbert" / "test_probs.npy", test)
    load_classifier.cache_clear()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass
    raw_metrics = classifier_metrics(y_test, mb_test)
    for key, want in MODERNBERT_REFERENCE.items():
        if abs(raw_metrics[key] - want) > 0.002:
            print(f"WARNING: ModernBERT {key} {raw_metrics[key]} differs from reference {want}")

    # TF-IDF and lookup for the combiner are fitted on `train` only (val must stay unseen).
    tfidf_models = {"tfidf_resume": ["resume"], "tfidf_both": ["resume", "job"]}
    probs_val, probs_test = {"modernbert": mb_val}, {"modernbert": mb_test}
    for name, cols in tfidf_models.items():
        predict = _fit_tfidf(cols, train)
        probs_val[name], probs_test[name] = predict(val), predict(test)
    probs_val["lookup"] = resume_lookup_probs(train, val)
    probs_test["lookup"] = resume_lookup_probs(train, test)

    cfg = Config.load()
    tag = cache / model_tag()
    pipe_val = _stage_features(compute_raws(val, tag / f"val_{len(val)}_0.pkl"), val, cfg)
    pipe_test = _stage_features(compute_raws(test, tag / f"test_{len(test)}_0.pkl"), test, cfg)
    pipe_test = pipe_test.reindex(columns=pipe_val.columns, fill_value=0)

    def features(names, side: str) -> np.ndarray:
        probs, pipe = (probs_val, pipe_val) if side == "val" else (probs_test, pipe_test)
        return np.hstack(
            [pipe.to_numpy(float) if n == "pipeline" else _log_probs(probs[n]) for n in names]
        )

    groups = val["job"].to_numpy()
    sets, fitted = {}, {}
    for set_name, names in ENSEMBLE_SETS.items():
        fit = fit_combiner(features(names, "val"), y_val, groups, features(names, "test"))
        fitted[set_name] = fit
        sets[set_name] = {
            "features": list(names),
            "C": fit["C"],
            "cv_macro_f1": round(fit["cv_macro_f1"], 4),
            "test": classifier_metrics(y_test, fit["test_probs"]),
        }

    # Cut-offs are chosen on val: raw ModernBERT's val probabilities, and for the ensemble the
    # out-of-fold val probabilities (in-sample ones would be overfit to the fitted combiner).
    mb_cuts = select_cuts(expected_score(mb_val), y_val)
    mb_cut_metrics, mb_cut_pred = _with_cuts(y_test, mb_test, mb_cuts)
    candidates = [s for s in ENSEMBLE_SETS if s not in ("modernbert_only", "no_modernbert")]
    best = max(candidates, key=lambda s: sets[s]["cv_macro_f1"])
    best_cuts = select_cuts(expected_score(fitted[best]["oof_probs"]), y_val)
    best_cut_metrics, best_cut_pred = _with_cuts(y_test, fitted[best]["test_probs"], best_cuts)

    # Predictions for the bootstrap; the simple baselines are refit on the full train split so
    # they match their own experiments' numbers.
    out = Path(pred_dir)
    write_predictions(out / "modernbert.csv", test, mb_test)
    write_predictions(out / "modernbert_cuts.csv", test, mb_test, mb_cut_pred)
    for name, cols in tfidf_models.items():
        write_predictions(out / f"{name}.csv", test, _fit_tfidf(cols, train_all)(test))
    write_predictions(out / "resume_lookup.csv", test, resume_lookup_probs(train_all, test))
    for set_name, fit in fitted.items():
        write_predictions(out / f"ensemble_{set_name}.csv", test, fit["test_probs"])
    write_predictions(out / "ensemble_best.csv", test, fitted[best]["test_probs"])
    write_predictions(
        out / "ensemble_best_cuts.csv", test, fitted[best]["test_probs"], best_cut_pred
    )

    return {
        "test": sets[best]["test"],
        "best_set": best,
        "modernbert_argmax": raw_metrics,
        "modernbert_cuts": {"cuts": list(mb_cuts), "test": mb_cut_metrics},
        "best_cuts": {"set": best, "cuts": list(best_cuts), "test": best_cut_metrics},
        "sets": sets,
        "pipeline_features": list(pipe_val.columns),
        "sizes": {"val": len(val), "test": len(test), "train": len(train)},
    }


def run_finetune(settings: TrainSettings, model_dir: Path, skip_training: bool = False) -> dict:
    train_all, test = _splits()
    train, val = job_disjoint_split(train_all, settings.val_frac, settings.seed)
    if skip_training and (model_dir / "training.json").exists():
        training = json.loads((model_dir / "training.json").read_text(encoding="utf-8"))
    else:
        training = train_classifier(settings, train, val, model_dir)
    load_classifier.cache_clear()
    model, tok = load_classifier(model_dir)

    def predict(resumes, jobs):
        return predict_probs(model, tok, resumes, jobs, settings.max_length)

    test_probs = predict(test["resume"], test["job"])
    swapped = shuffled_jobs(test)
    swapped_probs = predict(swapped["resume"], swapped["job"])
    rows, accuracy = synthetic_classifier(predict)
    return {
        "test": classifier_metrics(test["label"], test_probs),
        "shuffled_jobs": classifier_metrics(test["label"], swapped_probs),
        "synthetic": {"pair_accuracy": accuracy, "pairs": rows.to_dict("records")},
        "training": training,
        "model_dir": str(model_dir),
    }


def run_pipeline(
    names: tuple[str, str, str] | None = None,
    test_sample: int | None = None,
    train_sample: int = 1000,
    cache: Path = Path("results") / "cache",
) -> dict:
    from . import match
    from .data import load_fit_pairs
    from .evaluate import (
        compute_raws,
        gold_check,
        primary_metrics,
        stage_scores,
        synthetic_check,
        tune_config,
    )
    from .report import Config

    original = (match.BI_MODEL, match.CROSS_MODEL, match.NLI_MODEL)
    names = names or original
    try:
        match.BI_MODEL, match.CROSS_MODEL, match.NLI_MODEL = names
        match.load_models.cache_clear()
        folder = cache / match.model_tag()
        train = load_fit_pairs("train", sample=train_sample, seed=0)
        test = load_fit_pairs("test", sample=test_sample, seed=0)
        train_raws = compute_raws(train, folder / f"train_{len(train)}_0.pkl")
        test_raws = compute_raws(test, folder / f"test_{len(test)}_0.pkl")
        cfg, _ = tune_config(train_raws, train["label"], Config.load())
        table, _ = primary_metrics(
            stage_scores(train_raws, cfg),
            train["label"],
            stage_scores(test_raws, cfg),
            test["label"],
        )
        _, _, synthetic = synthetic_check(cfg)
        gold = gold_check(cfg)
    finally:
        match.BI_MODEL, match.CROSS_MODEL, match.NLI_MODEL = original
        match.load_models.cache_clear()
    rows = table.set_index("scorer").round(4)
    return {
        "test": rows.loc["combined"].to_dict(),
        "stages": rows.reset_index().to_dict("records"),
        "synthetic": synthetic,
        "gold": None if gold is None else gold.round(4).to_dict("records"),
        "models": dict(zip(("bi_encoder", "cross_encoder", "nli"), names, strict=True)),
        "config": asdict(cfg),
        "test_pairs": len(test),
        "train_pairs": len(train),
    }


def lenient_prf(predicted: list[list[str]], gold: list[set[str]]) -> tuple[float, float, float]:
    def inside(skill: str, phrase: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(skill.lower())}(?!\w)", phrase.lower()) is not None

    hits = sum(
        sum(any(inside(g, p) for g in gs) for p in ps)
        for ps, gs in zip(predicted, gold, strict=True)
    )
    found = sum(
        sum(any(inside(g, p) for p in ps) for g in gs)
        for ps, gs in zip(predicted, gold, strict=True)
    )
    n_pred = sum(len(ps) for ps in predicted)
    n_gold = sum(len(gs) for gs in gold)
    precision = hits / n_pred if n_pred else 0.0
    recall = found / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


SKILL_MODELS = ("jjzha/jobbert_skill_extraction", "jjzha/escoxlmr_skill_extraction")


def run_skill_extractors(jobs: int = 300) -> dict:
    from transformers import pipeline

    from . import data
    from .extract import extract_entities, load_nlp, segment_resume

    _, job, _ = data.load_matching()
    job = job.sample(min(jobs, len(job)), random_state=0)
    texts = job["job_description"].fillna("").tolist()
    gold = [{data.ALIASES.get(s, s) for s in data.parse_skill_list(r)} for r in job["clean_skills"]]
    skills, nlp = data.load_skill_dictionary(), load_nlp()
    units = [segment_resume(t) for t in texts]
    predicted = {
        "skill_list": [
            [e.text for e in extract_entities(u, skills, nlp) if e.type == "skill"] for u in units
        ]
    }
    device = 0 if _cuda() else -1
    for name in SKILL_MODELS:
        tagger = pipeline(
            "token-classification", model=name, aggregation_strategy="simple", device=device
        )
        predicted[name] = [
            [span["word"].strip() for line in u for span in tagger(line.text[:2000])] for u in units
        ]
    rows = []
    for method, spans in predicted.items():
        precision, recall, f1 = lenient_prf(spans, gold)
        rows.append(
            {
                "method": method,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "phrases_per_job": round(sum(map(len, spans)) / len(spans), 2),
            }
        )
    return {"skills": rows, "jobs": len(texts)}


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()


MINILM_BI = "sentence-transformers/all-MiniLM-L6-v2"
MPNET_BI = "sentence-transformers/all-mpnet-base-v2"
MXBAI_BI = "mixedbread-ai/mxbai-embed-large-v1"
MINILM_CROSS = "cross-encoder/ms-marco-MiniLM-L6-v2"
MXBAI_CROSS = "mixedbread-ai/mxbai-rerank-large-v1"
MINILM_NLI = "cross-encoder/nli-MiniLM2-L6-H768"
BASE_NLI = "cross-encoder/nli-deberta-v3-base"
BGE_BI = "BAAI/bge-large-en-v1.5"
BGE_CROSS = "BAAI/bge-reranker-v2-m3"
WANLI_NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
QWEN3_BI = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_CROSS = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
ZEROSHOT_NLI = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
SCREEN_TEST = 400
SCREEN_TRAIN = 500
SCREEN = (SCREEN_TEST, SCREEN_TRAIN)


def _pipelines() -> dict:
    from .match import BI_MODEL, CROSS_MODEL, NLI_MODEL

    return {
        "pipeline_large": ((BGE_BI, BGE_CROSS, WANLI_NLI), None, 1000),
        "pipeline_8gb": ((BI_MODEL, CROSS_MODEL, NLI_MODEL), None, 1000),
        "screen_large": ((BGE_BI, BGE_CROSS, WANLI_NLI), *SCREEN),
        "screen_bge_large": ((BGE_BI, BGE_CROSS, WANLI_NLI), *SCREEN),
        "screen_bi_minilm": ((MINILM_BI, BGE_CROSS, WANLI_NLI), *SCREEN),
        "screen_bi_mpnet": ((MPNET_BI, BGE_CROSS, WANLI_NLI), *SCREEN),
        "screen_bi_mxbai": ((MXBAI_BI, BGE_CROSS, WANLI_NLI), *SCREEN),
        "screen_bi_qwen3": ((QWEN3_BI, BGE_CROSS, WANLI_NLI), *SCREEN),
        "screen_cross_minilm": ((BGE_BI, MINILM_CROSS, WANLI_NLI), *SCREEN),
        "screen_cross_mxbai": ((BGE_BI, MXBAI_CROSS, WANLI_NLI), *SCREEN),
        "screen_cross_qwen3": ((BGE_BI, QWEN3_CROSS, WANLI_NLI), *SCREEN),
        "screen_nli_minilm": ((BGE_BI, BGE_CROSS, MINILM_NLI), *SCREEN),
        "screen_nli_deberta_base": ((BGE_BI, BGE_CROSS, BASE_NLI), *SCREEN),
        "screen_nli_zeroshot": ((BGE_BI, BGE_CROSS, ZEROSHOT_NLI), *SCREEN),
    }


PIPELINES = _pipelines()


def _earlier(**changes) -> TrainSettings:
    return TrainSettings(**{"epochs": 3, "batch": 4, "accum": 4, "max_length": 512, **changes})


FINETUNES = {
    "finetune_minilm": (
        _earlier(base=MINILM_CROSS, lr=3e-5, batch=16, accum=1, lora_rank=0),
        "fit-minilm",
    ),
    "finetune_jobbert": (
        _earlier(base="jjzha/jobbert-base-cased", lr=2e-5, lora_rank=0),
        "fit-jobbert",
    ),
    "finetune_deberta_large": (_earlier(base=FIT_LARGE), "fit-classifier-large"),
    "finetune_bge_reranker": (_earlier(base=BGE_CROSS), "fit-bge-reranker"),
    "finetune_modernbert_nli": (TrainSettings(), None),
}


def run(name: str, out_dir: Path = EXPERIMENTS_DIR, skip_training: bool = False) -> dict:
    model_root = default_model_dir()
    runners = {
        "resume_lookup": run_resume_lookup,
        "tfidf_resume": lambda: _tfidf(["resume"]),
        "tfidf_both": lambda: _tfidf(["resume", "job"]),
        "stacked_scores": run_stacked_scores,
        "ensemble_modernbert": run_ensemble_modernbert,
        **{
            name: (
                lambda settings=settings, folder=folder: run_finetune(
                    settings, model_root.parent / folder if folder else model_root, skip_training
                )
            )
            for name, (settings, folder) in FINETUNES.items()
        },
        **{name: (lambda args=args: run_pipeline(*args)) for name, args in PIPELINES.items()},
        "skill_extractors": run_skill_extractors,
    }
    if name not in runners:
        raise ValueError(f"unknown experiment {name!r}, expected one of {sorted(runners)}")
    record = runners[name]()
    save_experiment(out_dir, name, record)
    print(f"{name}: {record.get('test') or record.get('synthetic')}")
    return record
