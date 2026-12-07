import json
import pickle
from dataclasses import asdict, replace
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import data
from .report import (
    FINAL_FEATURES,
    FIT_LABELS,
    Config,
    build_report,
    final_probabilities,
    pipeline_features,
    run_models,
    sigmoid,
)

SCORERS = (
    "keyword_overlap",
    "sbert_document",
    "sbert_requirements",
    "cross_requirements",
    "strong_matches",
    "combined",
)
BASELINES = ("random_baseline", "majority_class")
GOLD_PATH = Path("data/gold_requirements.csv")
GOLD_TEMPLATE_PATH = Path("data/gold_requirements_to_label.csv")
MAX_CUT_CANDIDATES = 80
DECIMALS = 4


def apply_cuts(scores, cuts: tuple[float, float]) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    return (scores >= cuts[0]).astype(int) + (scores >= cuts[1]).astype(int)


def _cut_candidates(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(scores)
    mids = (unique[:-1] + unique[1:]) / 2 if len(unique) > 1 else unique
    if len(mids) > MAX_CUT_CANDIDATES:
        mids = np.unique(np.quantile(scores, np.linspace(0, 1, MAX_CUT_CANDIDATES)))
    return np.concatenate([[-np.inf], mids, [np.inf]])


def select_cuts(scores, labels) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    candidates = _cut_candidates(scores)
    best, best_cuts = -1.0, (candidates[0], candidates[-1])
    for i, lo in enumerate(candidates):
        for hi in candidates[i:]:
            f1 = f1_score(labels, apply_cuts(scores, (lo, hi)), average="macro", zero_division=0)
            if f1 > best:
                best, best_cuts = f1, (float(lo), float(hi))
    return best_cuts


def primary_metrics(
    train: pd.DataFrame,
    train_labels,
    test: pd.DataFrame,
    test_labels,
    labels: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)
    extremes = np.isin(test_labels, (0, 2))
    rows, cuts = [], {}
    for scorer in train.columns:
        tr = train[scorer].astype(float).fillna(0).to_numpy()
        te = test[scorer].astype(float).fillna(0).to_numpy()
        cuts[scorer] = select_cuts(tr, train_labels)
        predicted = (labels or {}).get(scorer, apply_cuts(te, cuts[scorer]))
        rows.append(
            {
                "scorer": scorer,
                "accuracy": float((predicted == test_labels).mean()),
                "spearman": spearmanr(te, test_labels).statistic if np.ptp(te) else np.nan,
                "roc_auc": roc_auc_score(test_labels[extremes] == 2, te[extremes]),
                "macro_f1": f1_score(test_labels, predicted, average="macro", zero_division=0),
                "precision": precision_score(
                    test_labels, predicted, average="macro", zero_division=0
                ),
                "recall": recall_score(test_labels, predicted, average="macro", zero_division=0),
            }
        )
    return pd.DataFrame(rows), cuts


def confusion_table(actual, predicted) -> pd.DataFrame:
    matrix = confusion_matrix(actual, predicted, labels=[0, 1, 2])
    table = pd.DataFrame(matrix, columns=list(FIT_LABELS))
    table.insert(0, "actual", list(FIT_LABELS))
    return table


def with_baselines(scores: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return scores.assign(random_baseline=rng.random(len(scores)), majority_class=0.0)


def extraction_prf(predicted: list[set[str]], gold: list[set[str]]) -> tuple[float, float, float]:
    tp = sum(len(p & g) for p, g in zip(predicted, gold, strict=True))
    n_pred = sum(len(p) for p in predicted)
    n_gold = sum(len(g) for g in gold)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def gold_metrics(gold: pd.DataFrame, predictions: dict[str, list[bool]]) -> pd.DataFrame:
    truth = (gold["label"].str.strip().str.lower() == "supported").to_numpy()
    vocab = gold["vocab_only"].astype(bool).to_numpy()
    rows = []
    for method, pred in predictions.items():
        pred = np.asarray(pred, dtype=bool)
        rows.append(
            {
                "method": method,
                "accuracy": float((pred == truth).mean()),
                "f1": f1_score(truth, pred, zero_division=0),
                "false_support_vocab_only": float(pred[vocab].mean()) if vocab.any() else None,
                "pairs": len(truth),
            }
        )
    return pd.DataFrame(rows)


def _resources():
    from .extract import load_nlp
    from .match import load_models

    return load_models(), load_nlp(), data.load_skill_dictionary()


def compute_raws(pairs: pd.DataFrame, cache: Path, k: int = 5) -> list:
    if cache.exists():
        raws = pickle.loads(cache.read_bytes())
    else:
        models, nlp, skills = _resources()
        raws = []
        for i, (resume, job) in enumerate(zip(pairs["resume"], pairs["job"], strict=True), 1):
            raws.append(run_models(resume, job, models=models, nlp=nlp, skills=skills, k=k))
            if i % 100 == 0 or i == len(pairs):
                print(f"  {cache.stem}: {i}/{len(pairs)} pairs", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(raws))
    for raw, resume, job in zip(raws, pairs["resume"], pairs["job"], strict=True):
        raw.resume_words, raw.job_words = len(resume.split()), len(job.split())
    return raws


def stage_scores(raws: list, cfg: Config) -> pd.DataFrame:
    return pd.DataFrame([build_report(raw, cfg)["stage_scores"] for raw in raws])[list(SCORERS)]


def app_labels(raws: list, cfg: Config) -> dict[str, np.ndarray]:
    if not cfg.final_weights:
        return {}
    return {"combined": np.array([FIT_LABELS.index(build_report(r, cfg)["label"]) for r in raws])}


def final_feature_rows(raws: list, cfg: Config) -> list[dict[str, float]]:
    plain = replace(cfg, final_weights=None)
    reports = [build_report(raw, plain) for raw in raws]
    return [
        pipeline_features(r["stage_scores"], r["counts"], raw)
        for raw, r in zip(raws, reports, strict=True)
    ]


def fit_final_step(rows: list[dict[str, float]], labels) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = np.array([[row[f] for f in FINAL_FEATURES] for row in rows])
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(scaler.transform(x), np.asarray(labels))
    return {
        "features": list(FINAL_FEATURES),
        "mean": np.round(scaler.mean_, 6).tolist(),
        "scale": np.round(scaler.scale_, 6).tolist(),
        "coef": np.round(model.coef_, 6).tolist(),
        "intercept": np.round(model.intercept_, 6).tolist(),
    }


CUTOFFS = [
    (cover, partial)
    for cover, partial in product((0.5, 0.6, 0.7, 0.8, 0.9), (0.05, 0.1, 0.2, 0.3, 0.5))
    if partial < cover
]


def fit_at_cutoffs(raws: list, labels, cfg: Config) -> tuple[Config, float]:
    rows = final_feature_rows(raws, cfg)
    weights = fit_final_step(rows, labels)
    predicted = [int(np.argmax(final_probabilities(row, weights))) for row in rows]
    f1 = f1_score(labels, predicted, average="macro", zero_division=0)
    return replace(cfg, final_weights=weights), float(f1)


def tuning_grid(
    raws: list, labels, base: Config, test_raws: list = (), test_labels=()
) -> pd.DataFrame:
    labels = np.asarray(labels)
    rows = []
    for cover, partial in CUTOFFS:
        cut = replace(base, cover_threshold=cover, partial_threshold=partial)
        cfg, f1 = fit_at_cutoffs(raws, labels, cut)
        row = {"cover": cover, "partial": partial, "train_macro_f1": f1}
        if len(test_raws):
            predicted = app_labels(test_raws, cfg)["combined"]
            row["test_macro_f1"] = float(
                f1_score(test_labels, predicted, average="macro", zero_division=0)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def tune_config(raws: list, labels, base: Config) -> tuple[Config, float]:
    grid = tuning_grid(raws, labels, base)
    best = grid.loc[grid["train_macro_f1"].idxmax()]
    cut = replace(
        base, cover_threshold=float(best["cover"]), partial_threshold=float(best["partial"])
    )
    return fit_at_cutoffs(raws, np.asarray(labels), cut)


def extraction_check() -> tuple[float, float, float, int]:
    from .extract import extract_entities, load_nlp, segment_resume, skill_set

    _, job, _ = data.load_matching()
    skills = data.load_skill_dictionary()
    nlp = load_nlp()
    predicted, gold = [], []
    for text, raw in zip(job["job_description"].fillna(""), job["clean_skills"], strict=True):
        predicted.append(skill_set(extract_entities(segment_resume(text), skills, nlp)))
        gold.append({data.ALIASES.get(s, s) for s in data.parse_skill_list(raw)})
    return (*extraction_prf(predicted, gold), len(job))


def write_gold_template(raws: list, path: Path = GOLD_TEMPLATE_PATH, per_pair: int = 5) -> int:
    rows = []
    for pair_id, raw in enumerate(raws):
        for req, cands in list(zip(raw.reqs, raw.candidates, strict=True))[:per_pair]:
            if cands:
                rows.append(
                    {
                        "pair_id": pair_id,
                        "requirement": req.text,
                        "evidence": raw.units[cands[0].unit].text,
                        "label": "",
                        "vocab_only": "",
                    }
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return len(rows)


def gold_check(cfg: Config, path: Path = GOLD_PATH) -> pd.DataFrame | None:
    if not path.exists():
        return None
    gold = pd.read_csv(path).dropna(subset=["label"])
    if gold.empty:
        return None
    models, _, _ = _resources()
    pairs = list(zip(gold["requirement"], gold["evidence"], strict=True))
    cross = [sigmoid(x) for x in models.cross.predict(pairs, show_progress_bar=False).tolist()]
    return gold_metrics(gold, {"cross_encoder": [c >= cfg.cover_threshold for c in cross]})


def _markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run(
    sample: int | None = None,
    seed: int = 0,
    out_dir: Path = Path("results"),
    tune: bool = False,
    train_sample: int = 1000,
    gold_pairs: int = 30,
    no_overlap: bool = False,
) -> dict:
    from .match import BI_MODEL, CROSS_MODEL, model_tag

    out_dir = Path(out_dir)
    cache = out_dir / "cache" / model_tag()
    test = data.load_fit_pairs("test", sample=sample, seed=seed)
    train = data.load_fit_pairs("train", sample=train_sample, seed=seed)
    if no_overlap:
        from .experiments import fair_pairs

        train, test = fair_pairs(train, test)
    print(f"Primary benchmark: {len(test)} test pairs, {len(train)} train pairs")
    train_raws = compute_raws(train, cache / f"train_{len(train)}_{seed}.pkl")
    test_raws = compute_raws(test, cache / f"test_{len(test)}_{seed}.pkl")

    cfg = Config.load()
    if tune:
        cfg, train_f1 = tune_config(train_raws, train["label"], cfg)
        cfg.save()
        print(f"Tuned config saved (train macro-F1 {train_f1:.3f}): {asdict(cfg)}")

    test_scores = stage_scores(test_raws, cfg)
    train_scores = with_baselines(stage_scores(train_raws, cfg), seed)
    app = app_labels(test_raws, cfg)
    primary, cuts = primary_metrics(
        train_scores,
        train["label"],
        with_baselines(test_scores, seed + 1),
        test["label"],
        app,
    )
    primary = primary.round(DECIMALS)
    primary.to_csv(out_dir / "primary.csv", index=False)
    primary_train, _ = primary_metrics(
        train_scores, train["label"], train_scores, train["label"], app_labels(train_raws, cfg)
    )
    primary_train.round(DECIMALS).to_csv(out_dir / "primary_train.csv", index=False)
    grid = tuning_grid(train_raws, train["label"], cfg, test_raws, test["label"])
    grid.round(DECIMALS).to_csv(out_dir / "tuning_grid.csv", index=False)
    confusion = confusion_table(
        test["label"],
        app.get("combined", apply_cuts(test_scores["combined"].fillna(0), cuts["combined"])),
    )
    confusion.to_csv(out_dir / "confusion.csv", index=False)

    precision, recall, f1, n_jobs = extraction_check()
    extraction = pd.DataFrame(
        [{"precision": precision, "recall": recall, "f1": f1, "jobs": n_jobs}]
    ).round(DECIMALS)
    extraction.to_csv(out_dir / "extraction.csv", index=False)

    write_gold_template(test_raws[:gold_pairs])
    gold = gold_check(cfg)
    if gold is not None:
        gold = gold.round(DECIMALS)
        gold.to_csv(out_dir / "gold.csv", index=False)

    metadata = {
        "date": date.today().isoformat(),
        "seed": seed,
        "sample_size": len(test),
        "train_sample_size": len(train),
        "datasets": {
            data.FIT_DATASET: data.FIT_REVISION,
            data.MATCH_DATASET: data.MATCH_REVISION,
        },
        "models": {"bi_encoder": BI_MODEL, "cross_encoder": CROSS_MODEL},
        "config": asdict(cfg),
        "label_order": list(FIT_LABELS),
        "train_cuts": {
            k: [round(v, DECIMALS) if np.isfinite(v) else None for v in c] for k, c in cuts.items()
        },
        "gold_labeled": gold is not None,
        "test_label_counts": {
            FIT_LABELS[k]: int(v) for k, v in test["label"].value_counts().sort_index().items()
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    sections = [
        "# Evaluation results",
        f"Run {metadata['date']}, seed {seed}, {len(test)} test pairs, {len(train)} train pairs.",
        "## Primary benchmark (resume-job fit)",
        _markdown(primary),
        "## Confusion matrix (combined scorer, test split)",
        _markdown(confusion),
        "## Skill extraction vs job.csv clean_skills (silver)",
        _markdown(extraction),
    ]
    if gold is not None:
        sections += ["## Hand-labeled requirement pairs", _markdown(gold)]
    (out_dir / "results.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(_markdown(primary))
    return metadata
