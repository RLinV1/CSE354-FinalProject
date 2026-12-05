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
from .match import BI_MODEL, CROSS_MODEL, NLI_MODEL, Candidate, doc_similarity, rerank, retrieve
from .verify import Verdict, decide, hypothesis, nli_probs, variant_key, variant_parts

CONFIG_PATH = Path(__file__).parent / "config.json"
FIT_LABELS = ("No Fit", "Potential Fit", "Good Fit")
ALL_VARIANTS = ("raw", "template", "raw+w1")


@dataclass(frozen=True)
class Config:
    k: int = 5
    hypothesis_form: str = "template"
    premise_window: int = 0
    support_threshold: float = 0.5
    contradiction_threshold: float = 0.5
    partial_threshold: float = 0.5
    coverage_weight: float = 0.7
    label_thresholds: tuple[float, float] = (40.0, 70.0)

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
    probs: dict[str, list[list[dict[str, float]]]]
    document_cosine: float | None


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def requirement_status(
    verdict: Verdict, cross_prob: float | None, keyword_hit: bool, cfg: Config
) -> str:
    if verdict.label == "supported":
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


def missing_qualifications(requirements: list[dict], missing_skills: set[str]) -> list[str]:
    result = [r["text"] for r in requirements if r["status"] == "missing"]
    seen = {t.lower() for t in result}
    result += [s for s in sorted(missing_skills) if s not in seen]
    return result


def premise_text(units: list[Unit], index: int, window: int = 0) -> str:
    section = units[index].section
    first = last = index
    while first > 0 and index - first < window and units[first - 1].section == section:
        first -= 1
    while last + 1 < len(units) and last - index < window and units[last + 1].section == section:
        last += 1
    return " ".join(u.text for u in units[first : last + 1])


def run_models(
    resume: str, job: str, *, models, nlp, skills, k: int = 5, variants=("template",)
) -> Raw:
    reqs = segment_job(job, skills)
    units = segment_resume(resume)
    req_texts = [u.text for u in reqs]
    unit_texts = [u.text for u in units]
    candidates = rerank(
        req_texts, unit_texts, retrieve(req_texts, unit_texts, models.bi, k), models.cross
    )
    probs = {}
    for variant in variants:
        form, window = variant_parts(variant)
        pairs = [
            (premise_text(units, c.unit, window), hypothesis(req_texts[r], form))
            for r, cands in enumerate(candidates)
            for c in cands
        ]
        flat = iter(nli_probs(pairs, models.nli))
        probs[variant] = [[next(flat) for _ in cands] for cands in candidates]
    doc = models.bi.encode(
        [resume, job], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False
    )
    return Raw(
        reqs,
        units,
        extract_entities(reqs, skills, nlp),
        extract_entities(units, skills, nlp),
        candidates,
        probs,
        float(doc[0] @ doc[1]),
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


def config_variant(cfg: Config) -> str:
    return variant_key(cfg.hypothesis_form, cfg.premise_window)


def build_report(raw: Raw, cfg: Config) -> dict:
    key = config_variant(cfg)
    if key not in raw.probs:
        raise ValueError(f"NLI variant {key!r} was not computed, available: {sorted(raw.probs)}")
    probs = raw.probs[key]
    resume_skills = skill_set(raw.resume_entities)
    overlap = keyword_overlap(skill_set(raw.job_entities), resume_skills)
    requirements, cross_best, supported = [], [], 0
    for r, (req, cands) in enumerate(zip(raw.reqs, raw.candidates, strict=True)):
        verdict = decide(
            [c.unit for c in cands], probs[r], cfg.support_threshold, cfg.contradiction_threshold
        )
        top_cross = sigmoid(cands[0].cross) if cands and cands[0].cross is not None else None
        req_skills = {e.norm for e in raw.job_entities if e.type == "skill" and e.unit == r}
        status = requirement_status(verdict, top_cross, bool(req_skills & resume_skills), cfg)
        supported += verdict.label == "supported"
        if top_cross is not None:
            cross_best.append(top_cross)
        pick = (
            verdict.unit if verdict.label != "unsupported" else (cands[0].unit if cands else None)
        )
        idx = next((i for i, c in enumerate(cands) if c.unit == pick), None)
        scores = {}
        if idx is not None:
            c, p = cands[idx], probs[r][idx]
            scores = {
                "bi": c.bi,
                "cross": c.cross,
                "cross_prob": sigmoid(c.cross) if c.cross is not None else None,
                "entailment": p["entailment"],
                "neutral": p["neutral"],
                "contradiction": p["contradiction"],
            }
        requirements.append(
            {
                "text": req.text,
                "status": status,
                "nli": verdict.label,
                "evidence": raw.units[pick].text if pick is not None else None,
                "evidence_section": raw.units[pick].section if pick is not None else None,
                "skills": sorted(req_skills),
                "scores": scores,
            }
        )
    statuses = [r["status"] for r in requirements]
    score = overall_score(statuses, overlap.score, cfg)
    sbert_req, _ = doc_similarity(raw.candidates)
    return {
        "overall_score": score,
        "label": fit_label(score, cfg),
        "counts": {s: statuses.count(s) for s in ("covered", "partial", "missing")},
        "requirements": requirements,
        "missing_qualifications": missing_qualifications(requirements, overlap.missing),
        "keyword_overlap": {
            "score": overlap.score,
            "found": sorted(overlap.found),
            "missing": sorted(overlap.missing),
        },
        "stage_scores": {
            "keyword_overlap": overlap.score,
            "sbert_document": raw.document_cosine,
            "sbert_requirements": sbert_req,
            "cross_requirements": _mean(cross_best),
            "nli_coverage": supported / len(raw.reqs) if raw.reqs else None,
            "combined": score / 100,
        },
        "job_entities": _entities_by_type(raw.job_entities),
        "resume_entities": _entities_by_type(raw.resume_entities),
        "config": asdict(cfg),
        "models": {"bi_encoder": BI_MODEL, "cross_encoder": CROSS_MODEL, "nli": NLI_MODEL},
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
    raw = run_models(
        resume, job, models=models, nlp=nlp, skills=skills, k=cfg.k, variants=(config_variant(cfg),)
    )
    return {**build_report(raw, cfg), "trained_fit": trained_fit(resume, job, classifier_dir)}
