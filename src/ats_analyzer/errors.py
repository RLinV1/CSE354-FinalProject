from pathlib import Path

import pandas as pd

from .report import FIT_LABELS, Config, build_report

FEATURES = ("requirements", "resume_words", "job_words", "keyword_overlap")


def error_rows(raws: list, pairs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for raw, label in zip(raws, pairs["label"], strict=True):
        report = build_report(raw, cfg)
        counts = report["counts"]
        rows.append(
            {
                "actual": FIT_LABELS[int(label)],
                "predicted": report["label"],
                "correct": report["label"] == FIT_LABELS[int(label)],
                "score": report["overall_score"],
                "requirements": sum(counts.values()),
                "strong": counts["covered"],
                "partial": counts["partial"],
                "missing": counts["missing"],
                "keyword_overlap": report["stage_scores"]["keyword_overlap"],
                "resume_words": raw.resume_words,
                "job_words": raw.job_words,
            }
        )
    return pd.DataFrame(rows)


def error_groups(rows: pd.DataFrame, buckets: int = 3) -> pd.DataFrame:
    parts = [("actual", rows["actual"])]
    for feature in FEATURES:
        values = rows[feature].astype(float).fillna(0)
        bins = pd.qcut(values, buckets, duplicates="drop")
        parts.append((feature, bins.map(lambda b: f"{b.left:.3g} to {b.right:.3g}")))
    table = []
    for feature, group in parts:
        for name, wrong in (~rows["correct"]).groupby(group, observed=True):
            table.append(
                {
                    "feature": feature,
                    "group": str(name),
                    "pairs": len(wrong),
                    "error_rate": round(float(wrong.mean()), 4),
                }
            )
    return pd.DataFrame(table)


def run(out_dir: Path = Path("results"), no_overlap: bool = False) -> pd.DataFrame:
    from . import data
    from .evaluate import compute_raws
    from .match import model_tag

    test = data.load_fit_pairs("test")
    if no_overlap:
        from .experiments import fair_pairs

        _, test = fair_pairs(data.load_fit_pairs("train", sample=1000, seed=0), test)
    raws = compute_raws(test, out_dir / "cache" / model_tag() / f"test_{len(test)}_0.pkl")
    rows = error_rows(raws, test, Config.load())
    groups = error_groups(rows)
    rows.to_csv(out_dir / "errors.csv", index_label="pair")
    groups.to_csv(out_dir / "error_groups.csv", index=False)
    return groups
