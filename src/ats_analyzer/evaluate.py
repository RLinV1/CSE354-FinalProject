import json
import pickle
from dataclasses import asdict, replace
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score, ndcg_score, roc_auc_score

from . import data
from .report import FIT_LABELS, Config, build_report, run_models, sigmoid
from .verify import FORMS, hypothesis, nli_probs

SCORERS = (
    "keyword_overlap",
    "sbert_document",
    "sbert_requirements",
    "cross_requirements",
    "nli_coverage",
    "combined",
)
BASELINES = ("random_baseline", "majority_class")
SYNTHETIC_DIR = Path(__file__).resolve().parents[2] / "samples" / "synthetic"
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
    train: pd.DataFrame, train_labels, test: pd.DataFrame, test_labels
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)
    extremes = np.isin(test_labels, (0, 2))
    rows, cuts = [], {}
    for scorer in train.columns:
        tr = train[scorer].astype(float).fillna(0).to_numpy()
        te = test[scorer].astype(float).fillna(0).to_numpy()
        cuts[scorer] = select_cuts(tr, train_labels)
        predicted = apply_cuts(te, cuts[scorer])
        rows.append(
            {
                "scorer": scorer,
                "accuracy": float((predicted == test_labels).mean()),
                "spearman": spearmanr(te, test_labels).statistic if np.ptp(te) else np.nan,
                "roc_auc": roc_auc_score(test_labels[extremes] == 2, te[extremes]),
                "macro_f1": f1_score(test_labels, predicted, average="macro", zero_division=0),
            }
        )
    return pd.DataFrame(rows), cuts


def confusion_table(actual, predicted) -> pd.DataFrame:
    matrix = confusion_matrix(actual, predicted, labels=[0, 1, 2])
    table = pd.DataFrame(matrix, columns=list(FIT_LABELS))
    table.insert(0, "actual", list(FIT_LABELS))
    return table


def synthetic_summary(pairs: pd.DataFrame, reqs: pd.DataFrame) -> dict:
    covered_expected = reqs["expected_status"] == "covered"
    covered_predicted = reqs["predicted_status"] == "covered"
    return {
        "pair_accuracy": float((pairs["expected_label"] == pairs["predicted_label"]).mean()),
        "requirement_accuracy": float((reqs["expected_status"] == reqs["predicted_status"]).mean()),
        "covered_detection_accuracy": float((covered_expected == covered_predicted).mean()),
        "pairs": len(pairs),
        "requirements": len(reqs),
    }


def synthetic_check(cfg: Config, root: Path = SYNTHETIC_DIR):
    models, nlp, skills = _resources()
    labels = pd.read_csv(root / "labels.csv")
    expected = pd.read_csv(root / "requirement_labels.csv")
    pair_rows, req_rows = [], []
    for row in labels.itertuples():
        raw = run_models(
            (root / "resumes" / row.resume).read_text(encoding="utf-8"),
            (root / "jobs" / row.job).read_text(encoding="utf-8"),
            models=models,
            nlp=nlp,
            skills=skills,
            k=cfg.k,
            forms=(cfg.hypothesis_form,),
        )
        report = build_report(raw, cfg)
        pair_rows.append(
            {
                "resume": row.resume,
                "job": row.job,
                "expected_label": row.expected_label,
                "predicted_label": report["label"],
                "score": report["overall_score"],
            }
        )
        found = {r["text"]: r for r in report["requirements"]}
        for exp in expected[expected["resume"] == row.resume].itertuples():
            hit = found.get(exp.requirement)
            req_rows.append(
                {
                    "resume": row.resume,
                    "requirement": exp.requirement,
                    "expected_status": exp.expected_status,
                    "predicted_status": hit["status"] if hit else "not extracted",
                    "evidence": hit["evidence"] if hit else None,
                }
            )
    pairs, reqs = pd.DataFrame(pair_rows), pd.DataFrame(req_rows)
    pairs["correct"] = pairs["expected_label"] == pairs["predicted_label"]
    reqs["correct"] = reqs["expected_status"] == reqs["predicted_status"]
    return pairs, reqs, synthetic_summary(pairs, reqs)


def with_baselines(scores: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return scores.assign(random_baseline=rng.random(len(scores)), majority_class=0.0)


def ndcg_by_job(df: pd.DataFrame, scorers, k: int = 10, min_candidates: int = 10) -> pd.DataFrame:
    groups = [g for _, g in df.groupby("job_id") if len(g) >= min_candidates]
    rows = []
    for scorer in scorers:
        values = [
            ndcg_score(
                [g["final_score"].to_numpy()], [g[scorer].astype(float).fillna(0).to_numpy()], k=k
            )
            for g in groups
        ]
        rows.append(
            {
                "scorer": scorer,
                f"ndcg@{k}": float(np.mean(values)) if values else None,
                "jobs": len(values),
            }
        )
    return pd.DataFrame(rows)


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


def compute_raws(pairs: pd.DataFrame, cache: Path, forms=FORMS, k: int = 5) -> list:
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    models, nlp, skills = _resources()
    raws = []
    for i, (resume, job) in enumerate(zip(pairs["resume"], pairs["job"], strict=True), 1):
        raws.append(
            run_models(resume, job, models=models, nlp=nlp, skills=skills, k=k, forms=forms)
        )
        if i % 100 == 0 or i == len(pairs):
            print(f"  {cache.stem}: {i}/{len(pairs)} pairs", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(raws))
    return raws


def stage_scores(raws: list, cfg: Config) -> pd.DataFrame:
    return pd.DataFrame([build_report(raw, cfg)["stage_scores"] for raw in raws])[list(SCORERS)]


def tune_config(raws: list, labels, base: Config) -> tuple[Config, float]:
    labels = np.asarray(labels)
    best, best_cfg = -1.0, base
    for form, support, partial in product(FORMS, (0.3, 0.4, 0.5, 0.6, 0.7), (0.1, 0.2, 0.3, 0.5)):
        cfg = replace(
            base, hypothesis_form=form, support_threshold=support, partial_threshold=partial
        )
        combined = stage_scores(raws, cfg)["combined"].to_numpy() * 100
        cuts = select_cuts(combined, labels)
        f1 = f1_score(labels, apply_cuts(combined, cuts), average="macro", zero_division=0)
        if f1 > best:
            lo = max(0.0, min(100.0, cuts[0]))
            hi = max(lo, min(100.0, cuts[1]))
            best, best_cfg = f1, replace(cfg, label_thresholds=(round(lo, 2), round(hi, 2)))
    return best_cfg, best


def secondary_pairs(jobs: int, per_job: int, seed: int) -> pd.DataFrame:
    cv, job, matches = data.load_matching()
    rng = np.random.default_rng(seed)
    counts = matches.groupby("job_id").size()
    eligible = np.sort(counts[counts >= 10].index.to_numpy())
    chosen = rng.choice(eligible, size=min(jobs, len(eligible)), replace=False)
    picked = (
        matches[matches["job_id"].isin(chosen)]
        .sample(frac=1, random_state=seed)
        .groupby("job_id")
        .head(per_job)
    )
    return (
        picked.merge(cv[["candidate_id", "resume_text"]], on="candidate_id")
        .merge(job[["job_id", "job_description"]], on="job_id")
        .rename(columns={"resume_text": "resume", "job_description": "job"})
    )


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
    predictions = {"cross_encoder": [c >= cfg.partial_threshold for c in cross]}
    for form in FORMS:
        probs = nli_probs([(e, hypothesis(r, form)) for r, e in pairs], models.nli)
        predictions[f"nli_{form}"] = [p["entailment"] >= cfg.support_threshold for p in probs]
    return gold_metrics(gold, predictions)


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
    jobs: int = 50,
    per_job: int = 40,
    gold_pairs: int = 30,
) -> dict:
    from .match import BI_MODEL, CROSS_MODEL, NLI_MODEL, model_tag

    out_dir = Path(out_dir)
    cache = out_dir / "cache" / model_tag()
    test = data.load_fit_pairs("test", sample=sample, seed=seed)
    train = data.load_fit_pairs("train", sample=train_sample, seed=seed)
    print(f"Primary benchmark: {len(test)} test pairs, {len(train)} train pairs")
    train_raws = compute_raws(train, cache / f"train_{len(train)}_{seed}.pkl")
    test_raws = compute_raws(test, cache / f"test_{len(test)}_{seed}.pkl")

    cfg = Config.load()
    if tune:
        cfg, train_f1 = tune_config(train_raws, train["label"], cfg)
        cfg.save()
        print(f"Tuned config saved (train macro-F1 {train_f1:.3f}): {asdict(cfg)}")

    test_scores = stage_scores(test_raws, cfg)
    primary, cuts = primary_metrics(
        with_baselines(stage_scores(train_raws, cfg), seed),
        train["label"],
        with_baselines(test_scores, seed + 1),
        test["label"],
    )
    primary = primary.round(DECIMALS)
    primary.to_csv(out_dir / "primary.csv", index=False)
    confusion = confusion_table(
        test["label"], apply_cuts(test_scores["combined"].fillna(0), cuts["combined"])
    )
    confusion.to_csv(out_dir / "confusion.csv", index=False)

    form_rows = []
    for form in FORMS:
        f_cfg = replace(cfg, hypothesis_form=form)
        table, _ = primary_metrics(
            stage_scores(train_raws, f_cfg)[["nli_coverage", "combined"]],
            train["label"],
            stage_scores(test_raws, f_cfg)[["nli_coverage", "combined"]],
            test["label"],
        )
        form_rows.append(table.assign(hypothesis_form=form))
    forms = pd.concat(form_rows).round(DECIMALS)
    forms.to_csv(out_dir / "hypothesis_forms.csv", index=False)

    print(f"Secondary benchmark: {jobs} jobs, up to {per_job} candidates each")
    sec = secondary_pairs(jobs, per_job, seed)
    sec_raws = compute_raws(
        sec, cache / f"secondary_{jobs}_{per_job}_{seed}.pkl", forms=(cfg.hypothesis_form,)
    )
    sec_scores = pd.concat([sec.reset_index(drop=True), stage_scores(sec_raws, cfg)], axis=1)
    secondary = ndcg_by_job(sec_scores, SCORERS).round(DECIMALS)
    secondary.to_csv(out_dir / "secondary.csv", index=False)

    precision, recall, f1, n_jobs = extraction_check()
    extraction = pd.DataFrame(
        [{"precision": precision, "recall": recall, "f1": f1, "jobs": n_jobs}]
    ).round(DECIMALS)
    extraction.to_csv(out_dir / "extraction.csv", index=False)

    syn_pairs, syn_reqs, syn_summary = synthetic_check(cfg)
    syn_pairs.round(DECIMALS).to_csv(out_dir / "synthetic_pairs.csv", index=False)
    syn_reqs.to_csv(out_dir / "synthetic_requirements.csv", index=False)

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
        "secondary_jobs": jobs,
        "secondary_candidates_per_job": per_job,
        "datasets": {
            data.FIT_DATASET: data.FIT_REVISION,
            data.MATCH_DATASET: data.MATCH_REVISION,
        },
        "models": {"bi_encoder": BI_MODEL, "cross_encoder": CROSS_MODEL, "nli": NLI_MODEL},
        "config": asdict(cfg),
        "label_order": list(FIT_LABELS),
        "train_cuts": {
            k: [round(v, DECIMALS) if np.isfinite(v) else None for v in c] for k, c in cuts.items()
        },
        "gold_labeled": gold is not None,
        "test_label_counts": {
            FIT_LABELS[k]: int(v) for k, v in test["label"].value_counts().sort_index().items()
        },
        "synthetic": {k: round(v, DECIMALS) for k, v in syn_summary.items()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    sections = [
        "# Evaluation results",
        f"Run {metadata['date']}, seed {seed}, {len(test)} test pairs, {len(train)} train pairs.",
        "## Primary benchmark (resume-job fit)",
        _markdown(primary),
        "## Confusion matrix (combined scorer, test split)",
        _markdown(confusion),
        "## Synthetic pairs with known answers",
        _markdown(pd.DataFrame([syn_summary]).round(DECIMALS)),
        "## NLI hypothesis forms",
        _markdown(forms),
        "## Secondary benchmark (NDCG@10, partly circular)",
        _markdown(secondary),
        "## Skill extraction vs job.csv clean_skills (silver)",
        _markdown(extraction),
    ]
    if gold is not None:
        sections += ["## Hand-labeled requirement pairs", _markdown(gold)]
    (out_dir / "results.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(_markdown(primary))
    return metadata
