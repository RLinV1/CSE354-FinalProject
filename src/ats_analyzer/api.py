import json
import math
import os
import threading
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .documents import DocumentError, read_document
from .experiments import (
    FINETUNES,
    PIPELINES,
    load_experiments,
    load_histories,
    load_skill_comparison,
)
from .report import analyze

ROOT = Path(__file__).parents[2]
DIST = ROOT / "web" / "dist"
SYNTHETIC = ROOT / "samples" / "synthetic"
TABLES = (
    "primary",
    "confusion",
    "extraction",
    "tuning_grid",
)
REFERENCE = ("random_baseline", "majority_class")
LOCK = threading.Lock()


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite(v) for v in value]
    return value


class FiniteJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        return super().render(finite(content))


class Pair(BaseModel):
    resume: str
    job: str


app = FastAPI(title="ATS Analyzer", default_response_class=FiniteJSONResponse)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def resources():
    from .data import load_skill_dictionary
    from .extract import load_nlp
    from .match import load_models
    from .report import Config

    return load_models(), load_nlp(), load_skill_dictionary(), Config.load()


def results_dir() -> Path:
    return Path(os.environ.get("ATS_RESULTS_DIR", ROOT / "results"))


def rows(path: Path) -> list[dict] | None:
    return pd.read_csv(path).to_dict("records") if path.exists() else None


@app.get("/api/health")
def health() -> dict:
    from .train import _device, default_model_dir

    return {
        "status": "ok",
        "classifier": (default_model_dir() / "config.json").exists(),
        "device": _device(),
    }


@app.post("/api/document")
def document(file: UploadFile) -> dict:
    try:
        return {"text": read_document(file.filename or "", file.file.read())}
    except DocumentError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/analyze")
def analyze_pair(pair: Pair) -> dict:
    if not pair.resume.strip():
        raise HTTPException(400, "Resume is empty. Paste text or upload a file.")
    if not pair.job.strip():
        raise HTTPException(400, "Job description is empty. Paste text or upload a file.")
    with LOCK:
        models, nlp, skills, cfg = resources()
        return analyze(pair.resume, pair.job, models=models, nlp=nlp, skills=skills, cfg=cfg)


@app.get("/api/results")
def results() -> dict:
    folder = results_dir()
    if not (folder / "primary.csv").exists():
        return {
            "available": False,
            "metadata": None,
            **dict.fromkeys(TABLES),
            "classifier_confusion": None,
        }
    meta = folder / "metadata.json"
    return {
        "available": True,
        "metadata": json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None,
        **{name: rows(folder / f"{name}.csv") for name in TABLES},
        "classifier_confusion": classifier_confusion(folder / "no_overlap"),
    }


def classifier_confusion(folder: Path) -> list[dict] | None:
    for name in models_in_app():
        path = folder / f"{name}.json"
        if name in FINETUNES and path.exists():
            return json.loads(path.read_text(encoding="utf-8")).get("confusion")
    return None


@app.get("/api/experiments")
def experiments() -> dict:
    folder = results_dir()
    primary = folder / "primary.csv"
    reference = []
    if primary.exists():
        table = pd.read_csv(primary)
        reference = table[table["scorer"].isin(REFERENCE)].to_dict("records")
    found = load_experiments(folder / "no_overlap").to_dict("records")
    return {
        "experiments": found,
        "old_split": load_experiments(folder / "experiments").to_dict("records"),
        "histories": load_histories(folder / "no_overlap").to_dict("records"),
        "reference": reference,
        "skills": load_skill_comparison(folder / "experiments"),
        "in_app": models_in_app() if found else [],
    }


def models_in_app() -> list[str]:
    from .match import BI_MODEL, CROSS_MODEL
    from .train import default_model_dir

    folder = default_model_dir().name.removesuffix("-no-overlap")
    classifier = [name for name, (_, saved) in FINETUNES.items() if saved == folder]
    pipeline = [
        name
        for name, (models, screen, _) in PIPELINES.items()
        if models == (BI_MODEL, CROSS_MODEL) and screen is None
    ]
    return classifier + pipeline


def preset(path: Path) -> dict:
    text = path.read_text(encoding="utf-8").strip()
    return {"id": path.stem, "title": text.splitlines()[0], "text": text}


@app.get("/api/presets")
def presets() -> dict:
    labels = pd.read_csv(SYNTHETIC / "labels.csv")
    return {
        "jobs": [preset(SYNTHETIC / "jobs" / name) for name in labels["job"].unique()],
        "resumes": [
            {
                **preset(SYNTHETIC / "resumes" / row.resume),
                "job": Path(row.job).stem,
                "label": row.expected_label,
            }
            for row in labels.itertuples()
        ],
    }


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str):
    if path == "api" or path.startswith("api/"):
        raise HTTPException(404, "Not Found")
    index = DIST / "index.html"
    if not index.exists():
        return {
            "message": "Frontend not built. Run npm run build in web/ or use the Vite dev server.",
            "api": "/api/health",
        }
    file = (DIST / path).resolve()
    if path and file.is_file() and file.is_relative_to(DIST.resolve()):
        return FileResponse(file)
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
