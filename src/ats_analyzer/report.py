import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .extract import (
    Entity,
    Unit,
    extract_entities,
    keyword_overlap,
    segment_job,
    segment_resume,
    skill_set,
)
from .match import BI_MODEL, CROSS_MODEL, Candidate, doc_similarity, rerank, retrieve

CONFIG_PATH = Path(__file__).parent / "config.json"
FIT_LABELS = ("No Fit", "Potential Fit", "Good Fit")
FINAL_FEATURES = (
    "keyword_overlap",
    "sbert_document",
    "sbert_requirements",
    "cross_requirements",
    "strong_matches",
    "share_partial",
    "share_missing",
    "requirements",
    "resume_words",
    "job_words",
)


@dataclass(frozen=True)
class Config:
    k: int = 5
    cover_threshold: float = 0.8
    partial_threshold: float = 0.5
    coverage_weight: float = 0.7
    label_thresholds: tuple[float, float] = (40.0, 70.0)
    final_weights: dict | None = None

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "Config":
        if not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in data.items() if k in known}
        if "label_thresholds" in data:
            data["label_thresholds"] = tuple(data["label_thresholds"])
        return cls(**data)


@dataclass
class Raw:
    reqs: list[Unit]
    units: list[Unit]
    job_entities: list[Entity]
    resume_entities: list[Entity]
    candidates: list[list[Candidate]]
    document_cosine: float | None
    resume_words: int = 0
    job_words: int = 0


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def requirement_status(cross_prob: float | None, keyword_hit: bool, cfg: Config) -> str:
    if cross_prob is not None and cross_prob >= cfg.cover_threshold:
        return "covered"
    if keyword_hit or (cross_prob is not None and cross_prob >= cfg.partial_threshold):
        return "partial"
    return "missing"


def overall_score(statuses: list[str], overlap: float | None, cfg: Config) -> float:
    coverage = (
        (statuses.count("covered") + 0.5 * statuses.count("partial")) / len(statuses)
        if statuses
        else None
    )
    if coverage is None and overlap is None:
        return 0.0
    if overlap is None:
        value = coverage
    elif coverage is None:
        value = overlap
    else:
        value = cfg.coverage_weight * coverage + (1 - cfg.coverage_weight) * overlap
    return round(100 * value, 2)


def fit_label(score: float, cfg: Config) -> str:
    low, high = cfg.label_thresholds
    return FIT_LABELS[(score >= low) + (score >= high)]


def pipeline_features(stages: dict, counts: dict, raw: Raw) -> dict[str, float]:
    n = max(1, sum(counts.values()))
    values = {
        **stages,
        "share_partial": counts["partial"] / n,
        "share_missing": counts["missing"] / n,
        "requirements": n,
        "resume_words": math.log1p(raw.resume_words),
        "job_words": math.log1p(raw.job_words),
    }
    return {f: float(values[f] or 0) for f in FINAL_FEATURES}


def final_probabilities(features: dict[str, float], weights: dict) -> list[float]:
    x = [
        (features[f] - m) / s
        for f, m, s in zip(weights["features"], weights["mean"], weights["scale"], strict=True)
    ]
    logits = [
        sum(c * v for c, v in zip(row, x, strict=True)) + b
        for row, b in zip(weights["coef"], weights["intercept"], strict=True)
    ]
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    return [e / sum(exps) for e in exps]


def missing_qualifications(requirements: list[dict], missing_skills: set[str]) -> list[str]:
    result = [r["text"] for r in requirements if r["status"] == "missing"]
    seen = {t.lower() for t in result}
    result += [s for s in sorted(missing_skills) if s not in seen]
    return result


def run_models(resume: str, job: str, *, models, nlp, skills, k: int = 5) -> Raw:
    reqs = segment_job(job, skills)
    units = segment_resume(resume)
    req_texts = [u.text for u in reqs]
    unit_texts = [u.text for u in units]
    candidates = rerank(
        req_texts, unit_texts, retrieve(req_texts, unit_texts, models.bi, k), models.cross
    )
    doc = models.bi.encode(
        [resume, job], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False
    )
    return Raw(
        reqs,
        units,
        extract_entities(reqs, skills, nlp),
        extract_entities(units, skills, nlp),
        candidates,
        float(doc[0] @ doc[1]),
        len(resume.split()),
        len(job.split()),
    )


def _entities_by_type(entities: list[Entity]) -> dict[str, list[str]]:
    grouped: dict[str, set[str]] = {}
    for e in entities:
        grouped.setdefault(e.type, set()).add(
            str(e.value) if e.type == "experience_years" else e.norm
        )
    return {k: sorted(v) for k, v in grouped.items()}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_report(raw: Raw, cfg: Config) -> dict:
    resume_skills = skill_set(raw.resume_entities)
    overlap = keyword_overlap(skill_set(raw.job_entities), resume_skills)
    requirements, cross_best = [], []
    for r, (req, cands) in enumerate(zip(raw.reqs, raw.candidates, strict=True)):
        top = cands[0] if cands else None
        top_cross = sigmoid(top.cross) if top is not None and top.cross is not None else None
        req_skills = {e.norm for e in raw.job_entities if e.type == "skill" and e.unit == r}
        status = requirement_status(top_cross, bool(req_skills & resume_skills), cfg)
        if top_cross is not None:
            cross_best.append(top_cross)
        pick = top.unit if top is not None else None
        scores = (
            {"bi": top.bi, "cross": top.cross, "cross_prob": top_cross} if top is not None else {}
        )
        requirements.append(
            {
                "text": req.text,
                "status": status,
                "evidence": raw.units[pick].text if pick is not None else None,
                "evidence_section": raw.units[pick].section if pick is not None else None,
                "skills": sorted(req_skills),
                "scores": scores,
            }
        )
    statuses = [r["status"] for r in requirements]
    counts = {s: statuses.count(s) for s in ("covered", "partial", "missing")}
    sbert_req, _ = doc_similarity(raw.candidates)
    stages = {
        "keyword_overlap": overlap.score,
        "sbert_document": raw.document_cosine,
        "sbert_requirements": sbert_req,
        "cross_requirements": _mean(cross_best),
        "strong_matches": counts["covered"] / len(statuses) if statuses else None,
    }
    final = None
    if cfg.final_weights:
        probs = final_probabilities(pipeline_features(stages, counts, raw), cfg.final_weights)
        final = dict(zip(FIT_LABELS, probs, strict=True))
        score = round(100 * (probs[2] + 0.5 * probs[1]), 2)
        label = FIT_LABELS[probs.index(max(probs))]
    else:
        score = overall_score(statuses, overlap.score, cfg)
        label = fit_label(score, cfg)
    return {
        "overall_score": score,
        "label": label,
        "final_probabilities": final,
        "counts": counts,
        "requirements": requirements,
        "missing_qualifications": missing_qualifications(requirements, overlap.missing),
        "keyword_overlap": {
            "score": overlap.score,
            "found": sorted(overlap.found),
            "missing": sorted(overlap.missing),
        },
        "stage_scores": {**stages, "combined": score / 100},
        "job_entities": _entities_by_type(raw.job_entities),
        "resume_entities": _entities_by_type(raw.resume_entities),
        "config": asdict(cfg),
        "models": {"bi_encoder": BI_MODEL, "cross_encoder": CROSS_MODEL},
    }


def trained_fit(resume: str, job: str, path: Path | None = None) -> dict | None:
    from . import train

    loaded = train.load_classifier(path)
    if loaded is None:
        return None
    folder = Path(path) if path is not None else train.default_model_dir()
    record = folder / "training.json"
    settings = (
        json.loads(record.read_text(encoding="utf-8")).get("settings", {})
        if record.exists()
        else {}
    )
    probs = train.predict_probs(*loaded, [resume], [job], settings.get("max_length", 512))[0]
    return {
        "label": FIT_LABELS[int(probs.argmax())],
        "probabilities": {name: float(p) for name, p in zip(FIT_LABELS, probs, strict=True)},
        "model": settings.get("base", folder.name),
    }


def analyze(
    resume: str, job: str, *, models, nlp, skills, cfg: Config, classifier_dir: Path | None = None
) -> dict:
    raw = run_models(resume, job, models=models, nlp=nlp, skills=skills, k=cfg.k)
    return {**build_report(raw, cfg), "trained_fit": trained_fit(resume, job, classifier_dir)}
