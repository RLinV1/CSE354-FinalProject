import os
from pathlib import Path

import streamlit as st

from ats_analyzer.documents import DocumentError, read_document

ROOT = Path(__file__).parent.parent


def load_upload(name: str, data: bytes) -> tuple[str | None, str | None]:
    try:
        return read_document(name, data), None
    except DocumentError as exc:
        return None, str(exc)


@st.cache_resource(show_spinner=False)
def resources():
    from ats_analyzer.data import load_skill_dictionary
    from ats_analyzer.extract import load_nlp
    from ats_analyzer.match import load_models
    from ats_analyzer.report import Config

    return load_models(), load_nlp(), load_skill_dictionary(), Config.load()


def analyze_text(resume: str, job: str) -> dict:
    from ats_analyzer.report import analyze

    models, nlp, skills, cfg = resources()
    return analyze(resume, job, models=models, nlp=nlp, skills=skills, cfg=cfg)


def results_dir() -> Path:
    return Path(os.environ.get("ATS_RESULTS_DIR", ROOT / "results"))
