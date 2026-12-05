"""Cluster bootstrap over saved per-pair test predictions.

Pairs share job descriptions, so whole jobs are resampled (with all their rows) to keep the
intervals honest. Every model is scored on the same resamples, which makes paired differences
meaningful.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS = ("macro_f1", "roc_auc", "spearman")
PREDICTION_COLUMNS = ("row", "job_key", "label", "pred", "roc_score", "rank_score")
COMPARISONS = (
    ("modernbert", "tfidf_resume"),
    ("modernbert", "resume_lookup"),
    ("ensemble_best", "modernbert"),
    ("ensemble_best", "tfidf_resume"),
    ("modernbert_cuts", "modernbert"),
    ("pipeline_combined", "pipeline_cross_requirements"),
    ("pipeline_combined", "pipeline_keyword_overlap"),
)


def _macro_f1(labels: np.ndarray, pred: np.ndarray) -> float:
    k = 3
    tp = np.bincount(labels[labels == pred], minlength=k).astype(float)
    pred_n = np.bincount(pred, minlength=k)
    true_n = np.bincount(labels, minlength=k)
    denom = pred_n + true_n
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def _roc_auc(labels: np.ndarray, score: np.ndarray) -> float:
    keep = (labels == 0) | (labels == 2)
    y, s = labels[keep] == 2, score[keep]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _spearman(labels: np.ndarray, score: np.ndarray) -> float:
    if np.ptp(score) == 0 or np.ptp(labels) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(score), rankdata(labels))[0, 1])


def point_metrics(labels, pred, roc_score, rank_score) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    pred = np.asarray(pred, dtype=int)
    roc_score = np.asarray(roc_score, dtype=float)
    rank_score = np.asarray(rank_score, dtype=float)
    return {
        "macro_f1": _macro_f1(labels, pred),
        "roc_auc": _roc_auc(labels, roc_score),
        "spearman": _spearman(labels, rank_score),
    }


def load_predictions(folder: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for path in sorted(Path(folder).glob("*.csv")):
        df = pd.read_csv(path)
        if set(PREDICTION_COLUMNS) <= set(df.columns):
            out[path.stem] = df.sort_values("row").reset_index(drop=True)
    return out


def cluster_resamples(job_keys, n: int, seed: int) -> list[np.ndarray]:
    """Row indices for `n` resamples; each draws whole jobs with replacement."""
    keys = np.asarray(job_keys)
    jobs, inverse = np.unique(keys, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(jobs) + 1))
    rows_by_job = [order[bounds[i] : bounds[i + 1]] for i in range(len(jobs))]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(jobs), size=(n, len(jobs)))
    return [np.concatenate([rows_by_job[j] for j in d]) for d in draws]


def metric_draws(df: pd.DataFrame, resamples: list[np.ndarray]) -> dict[str, np.ndarray]:
    labels = df["label"].to_numpy(int)
    pred = df["pred"].to_numpy(int)
    roc = df["roc_score"].to_numpy(float)
    rank = df["rank_score"].to_numpy(float)
    out = {m: np.empty(len(resamples)) for m in METRICS}
    for i, idx in enumerate(resamples):
        for m, v in point_metrics(labels[idx], pred[idx], roc[idx], rank[idx]).items():
            out[m][i] = v
    return out


def _interval(draws: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def _common(preds: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    rows = set.intersection(*(set(df["row"]) for df in preds.values()))
    if any(len(rows) != len(df) for df in preds.values()):
        print(f"warning: prediction files differ in rows; using the {len(rows)} shared rows")
    return {
        k: df[df["row"].isin(rows)].sort_values("row").reset_index(drop=True)
        for k, df in preds.items()
    }


def bootstrap(
    preds: dict[str, pd.DataFrame], n: int = 2000, seed: int = 0, comparisons=COMPARISONS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not preds:
        return pd.DataFrame(), pd.DataFrame()
    preds = _common(preds)
    first = next(iter(preds.values()))
    resamples = cluster_resamples(first["job_key"], n, seed)
    draws = {name: metric_draws(df, resamples) for name, df in preds.items()}
    rows = []
    for name, df in preds.items():
        point = point_metrics(df["label"], df["pred"], df["roc_score"], df["rank_score"])
        for m in METRICS:
            lo, hi = _interval(draws[name][m])
            rows.append(
                {"model": name, "metric": m, "estimate": point[m], "lo": lo, "hi": hi, "n": n}
            )
    pairs = []
    for a, b in comparisons:
        if a not in draws or b not in draws:
            continue
        for m in METRICS:
            diff = draws[a][m] - draws[b][m]
            lo, hi = _interval(diff)
            pa = point_metrics(**_cols(preds[a]))[m]
            pb = point_metrics(**_cols(preds[b]))[m]
            valid = ~np.isnan(diff)
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "metric": m,
                    "diff": pa - pb,
                    "lo": lo,
                    "hi": hi,
                    "share_of_resamples_a_better": float((diff[valid] > 0).mean()),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def _cols(df: pd.DataFrame) -> dict:
    return {
        "labels": df["label"],
        "pred": df["pred"],
        "roc_score": df["roc_score"],
        "rank_score": df["rank_score"],
    }


def run(folder: Path, n: int, seed: int, out_dir: Path = Path("results")) -> None:
    preds = load_predictions(folder)
    print(f"{len(preds)} prediction files: {', '.join(preds)}")
    table, pairs = bootstrap(preds, n, seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "bootstrap.csv", index=False)
    pairs.to_csv(out_dir / "bootstrap_pairs.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(pairs.round(4).to_string(index=False))
