import json
import re
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .train import (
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

EXPERIMENTS_DIR = Path("results") / "experiments"
EXPERIMENTS = {
    "resume_lookup": (
        "Shortcut: guess from the resume alone",
        "Never reads the job. If a resume was mostly labeled Good Fit in training, it says"
        " Good Fit again. Shows how much the labels depend on the resume alone.",
    ),
    "tfidf_resume": (
        "Word-count model, resume only",
        "Learns which resume words go with each answer. Never sees the job. It counts words"
        " such as Python or nurse and learns from the training pairs which words come with"
        " each label. On the old split it scored well because the same resumes appeared in"
        " training and testing, so it partly memorised them.",
    ),
    "tfidf_both": (
        "Word-count model, resume and job",
        "The same word-count model, but it also reads the job description.",
    ),
    "stacked_scores": (
        "Pipeline, MiniLM, learned weights plus length",
        "The MiniLM pipeline's step scores plus resume and job length, weighted by a model"
        " learned from the training pairs.",
    ),
    "finetune_deberta": (
        "AI model trained on our data (DeBERTa-v3-base, 184M parameters)",
        "A language model that already reads English well, trained further on our labeled"
        " pairs so it learns to pick the label itself.",
    ),
    "finetune_deberta_large": (
        "Largest AI model trained on our data (DeBERTa-v3-large, 435M parameters)",
        "The biggest language model that fits our 6 GB laptop GPU, trained on our labeled"
        " pairs. To fit, only small add-on layers are trained (LoRA) and the rest stays"
        " fixed.",
    ),
    "pipeline_minilm": (
        "Our pipeline in the app (MiniLM)",
        "The pipeline the Analyze page runs. A requirement is met when the re-ranker"
        " rates its best resume line above a cut-off, and step 5 weights learned from"
        " training pairs combine the results with resume and job length.",
    ),
    "pipeline_minilm_nli": (
        "Pipeline, MiniLM, NLI decides",
        "Earlier version: an NLI model decided whether a resume line proves the requirement.",
    ),
    "pipeline_large": (
        "Pipeline, BGE-large, re-ranker decides",
        "The app's pipeline with BGE-large and BGE-reranker-v2-m3 for steps 2 and 3.",
    ),
    "pipeline_large_nli": (
        "Pipeline, BGE-large, NLI decides",
        "Earlier version: DeBERTa-v3-large NLI decided whether a line proves the requirement.",
    ),
    "finetune_minilm": (
        "Small AI model trained on our data (MiniLM re-ranker, 22M parameters)",
        "A small language model trained on our labeled pairs, to see how much model size matters.",
    ),
    "finetune_jobbert": (
        "Job-ad AI model trained on our data (JobBERT, 110M parameters)",
        "A language model that first learned from job postings, trained on our labeled"
        " pairs, to see whether knowing job-ad wording helps.",
    ),
    "finetune_bge_reranker": (
        "Large search re-ranker trained on our data (BGE-reranker-v2-m3, 568M parameters)",
        "The pipeline's step-3 model (it ranks resume lines by relevance) trained on our"
        " labeled pairs, to compare it with a similar-size model from step 4.",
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
    "skill_extractors": (
        "Skill finding: our skill list vs two job-ad skill models",
        "Compares step 1's skill list with JobBERT and ESCOXLM-R skill extractors on job.csv.",
    ),
    "nli_deberta": (
        "Earlier: our pipeline with a bigger evidence model (DeBERTa-v3-base)",
        "Our pipeline with a bigger model for the last step, which decides"
        " whether a resume line proves a requirement.",
    ),
}
JOB_BLIND = frozenset({"resume_lookup", "tfidf_resume"})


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
        shuffled = rec.get("shuffled_jobs", {})
        resume_swap = rec.get("shuffled_resumes", {})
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
                "resume_swap_macro_f1": resume_swap.get("macro_f1"),
                "resume_swap_roc_auc": resume_swap.get("roc_auc"),
                "date": rec.get("date"),
                "base_model": settings.get("base"),
                "lora_rank": settings.get("lora_rank"),
                "round": rec.get("round") or (2 if rec["name"] in SECOND_ROUND else 1),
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


def shuffled_resumes(test: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    flipped = test.rename(columns={"resume": "job", "job": "resume"})
    return shuffled_jobs(flipped, seed).rename(columns={"resume": "job", "job": "resume"})


def _splits(no_overlap: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .data import load_fit_pairs

    train, test = load_fit_pairs("train"), load_fit_pairs("test")
    if not no_overlap:
        return train, test
    held = held_out_resumes(train, test)
    return train[~train["resume"].isin(held)], test[test["resume"].isin(held)]


def no_overlap_resumes() -> tuple[set[str], set[str]]:
    from .data import load_fit_pairs

    train, test = load_fit_pairs("train"), load_fit_pairs("test")
    held = held_out_resumes(train, test)
    return set(train["resume"]) - held, set(test["resume"]) & held


def fair_pairs(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep_train, keep_test = no_overlap_resumes()
    return train[train["resume"].isin(keep_train)], test[test["resume"].isin(keep_test)]


def _tfidf(columns: list[str], no_overlap: bool = False) -> dict:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    train, test = _splits(no_overlap)
    vecs = {
        c: TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(
            train[c]
        )
        for c in columns
    }
    model = LogisticRegression(max_iter=2000, C=4, class_weight="balanced")
    model.fit(hstack([vecs[c].transform(train[c]) for c in columns]), train["label"])

    def score(pairs: pd.DataFrame) -> dict:
        probs = model.predict_proba(hstack([vecs[c].transform(pairs[c]) for c in columns]))
        return classifier_metrics(pairs["label"], probs)

    return {
        "test": score(test),
        "shuffled_jobs": score(shuffled_jobs(test)),
        "shuffled_resumes": score(shuffled_resumes(test)),
        "columns": columns,
    }


def run_resume_lookup(no_overlap: bool = False) -> dict:
    train, test = _splits(no_overlap)
    return {
        "test": classifier_metrics(test["label"], resume_lookup_probs(train, test)),
        "shuffled_jobs": classifier_metrics(
            test["label"], resume_lookup_probs(train, shuffled_jobs(test))
        ),
        "shuffled_resumes": classifier_metrics(
            test["label"], resume_lookup_probs(train, shuffled_resumes(test))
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


def run_stacked_scores(cache: Path = Path("results") / "cache", no_overlap: bool = False) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .data import load_fit_pairs
    from .evaluate import compute_raws
    from .match import model_tag
    from .report import Config

    cache = cache / model_tag((MINILM_BI, MINILM_CROSS))
    train = load_fit_pairs("train", sample=1000, seed=0)
    test = load_fit_pairs("test")
    if no_overlap:
        train, test = fair_pairs(train, test)
    cfg = Config.load()
    train_raws = compute_raws(train, cache / f"train_{len(train)}_0.pkl")
    test_raws = compute_raws(test, cache / f"test_{len(test)}_0.pkl")
    x_train = _stage_features(train_raws, train, cfg)
    x_test = _stage_features(test_raws, test, cfg)
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    )
    probs = model.fit(x_train, train["label"]).predict_proba(x_test)
    return {"test": classifier_metrics(test["label"], probs), "features": list(x_train.columns)}


def run_finetune(
    settings: TrainSettings, model_dir: Path, skip_training: bool = False, no_overlap: bool = False
) -> dict:
    if no_overlap:
        train, val, test = resume_disjoint_split(*_splits())
    else:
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
    resume_swapped = shuffled_resumes(test)
    resume_swapped_probs = predict(resume_swapped["resume"], resume_swapped["job"])
    return {
        "test": classifier_metrics(test["label"], test_probs),
        "shuffled_jobs": classifier_metrics(test["label"], swapped_probs),
        "shuffled_resumes": classifier_metrics(test["label"], resume_swapped_probs),
        "training": training,
        "model_dir": str(model_dir),
    }


def run_pipeline(
    names: tuple[str, str] | None = None,
    test_sample: int | None = None,
    train_sample: int = 1000,
    cache: Path = Path("results") / "cache",
    no_overlap: bool = False,
) -> dict:
    from . import match
    from .data import load_fit_pairs
    from .evaluate import app_labels, compute_raws, primary_metrics, stage_scores, tune_config
    from .report import Config

    original = (match.BI_MODEL, match.CROSS_MODEL)
    names = names or original
    try:
        match.BI_MODEL, match.CROSS_MODEL = names
        match.load_models.cache_clear()
        folder = cache / match.model_tag()
        train = load_fit_pairs("train", sample=train_sample, seed=0)
        test = load_fit_pairs("test", sample=test_sample, seed=0)
        if no_overlap:
            train, test = fair_pairs(train, test)
        train_raws = compute_raws(train, folder / f"train_{len(train)}_0.pkl")
        test_raws = compute_raws(test, folder / f"test_{len(test)}_0.pkl")
        cfg, _ = tune_config(train_raws, train["label"], Config.load())
        table, _ = primary_metrics(
            stage_scores(train_raws, cfg),
            train["label"],
            stage_scores(test_raws, cfg),
            test["label"],
            app_labels(test_raws, cfg),
        )
    finally:
        match.BI_MODEL, match.CROSS_MODEL = original
        match.load_models.cache_clear()
    rows = table.set_index("scorer").round(4)
    return {
        "test": rows.loc["combined"].to_dict(),
        "stages": rows.reset_index().to_dict("records"),
        "models": dict(zip(("bi_encoder", "cross_encoder"), names, strict=True)),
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


def _skill_tagger(name: str, device: int):
    from transformers import AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(name, model_max_length=512)
    return pipeline(
        "token-classification",
        model=name,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        stride=64,
        device=device,
    )


def skill_phrases(spans: list[dict]) -> list[str]:
    phrases, end = [], None
    for span in spans:
        word = span["word"].strip()
        if span["entity_group"] == "I" and phrases and span["start"] - end <= 1:
            phrases[-1] = f"{phrases[-1]} {word}"
        else:
            phrases.append(word)
        end = span["end"]
    return phrases


def run_skill_extractors(jobs: int = 300) -> dict:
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
        tagger = _skill_tagger(name, device)
        predicted[name] = [
            [phrase for line in u for phrase in skill_phrases(tagger(line.text.lower()))]
            for u in units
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


LARGE_BI = "BAAI/bge-large-en-v1.5"
LARGE_CROSS = "BAAI/bge-reranker-v2-m3"
MINILM_BI = "sentence-transformers/all-MiniLM-L6-v2"
MPNET_BI = "sentence-transformers/all-mpnet-base-v2"
MXBAI_BI = "mixedbread-ai/mxbai-embed-large-v1"
MINILM_CROSS = "cross-encoder/ms-marco-MiniLM-L6-v2"
MXBAI_CROSS = "mixedbread-ai/mxbai-rerank-large-v1"
SCREEN = 400


def _pipelines() -> dict:
    return {
        "pipeline_minilm": ((MINILM_BI, MINILM_CROSS), None, 1000),
        "pipeline_large": ((LARGE_BI, LARGE_CROSS), None, 1000),
        "screen_large": ((LARGE_BI, LARGE_CROSS), SCREEN, SCREEN),
        "screen_bi_minilm": ((MINILM_BI, LARGE_CROSS), SCREEN, SCREEN),
        "screen_bi_mpnet": ((MPNET_BI, LARGE_CROSS), SCREEN, SCREEN),
        "screen_bi_mxbai": ((MXBAI_BI, LARGE_CROSS), SCREEN, SCREEN),
        "screen_cross_minilm": ((LARGE_BI, MINILM_CROSS), SCREEN, SCREEN),
        "screen_cross_mxbai": ((LARGE_BI, MXBAI_CROSS), SCREEN, SCREEN),
    }


PIPELINES = _pipelines()

FINETUNES = {
    "finetune_deberta": (
        TrainSettings(
            base="cross-encoder/nli-deberta-v3-base", lr=2e-5, val_frac=0.15, lora_rank=0
        ),
        "fit-classifier",
    ),
    "finetune_minilm": (
        TrainSettings(base=MINILM_CROSS, lr=3e-5, batch=16, accum=1, lora_rank=0),
        "fit-minilm",
    ),
    "finetune_jobbert": (
        TrainSettings(base="jjzha/jobbert-base-cased", lr=2e-5, lora_rank=0),
        "fit-jobbert",
    ),
    "finetune_deberta_large": (TrainSettings(), "fit-classifier-large"),
    "finetune_bge_reranker": (TrainSettings(base="BAAI/bge-reranker-v2-m3"), "fit-bge-reranker"),
}

SECOND_ROUND = ({*FINETUNES, *PIPELINES} - {"pipeline_minilm", "finetune_deberta"}) | {
    "skill_extractors",
    "pipeline_large_nli",
}


def run(
    name: str,
    out_dir: Path = EXPERIMENTS_DIR,
    skip_training: bool = False,
    no_overlap: bool = False,
) -> dict:
    model_root = default_model_dir().parent
    suffix = "-no-overlap" if no_overlap else ""
    runners = {
        "resume_lookup": lambda: run_resume_lookup(no_overlap),
        "tfidf_resume": lambda: _tfidf(["resume"], no_overlap),
        "tfidf_both": lambda: _tfidf(["resume", "job"], no_overlap),
        "stacked_scores": lambda: run_stacked_scores(no_overlap=no_overlap),
        **{
            name: (
                lambda settings=settings, folder=folder: run_finetune(
                    settings,
                    model_root / f"{folder}{suffix}",
                    skip_training,
                    no_overlap,
                )
            )
            for name, (settings, folder) in FINETUNES.items()
        },
        **{
            name: (lambda args=args: run_pipeline(*args, no_overlap=no_overlap))
            for name, args in PIPELINES.items()
        },
        "skill_extractors": run_skill_extractors,
    }
    if name not in runners:
        raise ValueError(f"unknown experiment {name!r}, expected one of {sorted(runners)}")
    record = runners[name]()
    save_experiment(out_dir, name, record)
    print(f"{name}: {record.get('test')}")
    return record
