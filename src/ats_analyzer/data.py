import ast
import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from spacy.lang.en.stop_words import STOP_WORDS

FIT_DATASET = "cnamuangtoun/resume-job-description-fit"
FIT_REVISION = "08978e21714984bb417547d2c0f9b477f5298163"
MATCH_DATASET = "nonameee12233/job-resume-matching"
MATCH_REVISION = "6186dded39f983b96a1a2eb4d1ecf365a90a46f9"

LABELS = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}

SKILLS_PATH = Path(__file__).parent / "skills.json"

GENERIC = frozenset(
    """
    processes quality financial access word policies client clients materials progress closing
    managing functional forms delivery proposals market phone engineer email concept basic funds
    strategy written development production utilities receiving content drawing page government
    agency book balance benefits direction approach works organizational strategic layout focus
    view hiring design threads innovation explorer writer express navy features reading ordering
    read developer academic integration driving implementation win apple oil doors requirement
    requirements pick fast promotion conferences streamline speaking logic operations charts image
    producing window grants monitors natural scheme tables intel instruction inventor basis cases
    plan competitive advanced clarity coach business engineering designing developing developer
    detail-oriented results-oriented self-motivated self-starter 2000 com ca dc mb ad os hp ann
    skills skill software
    support solutions services technology strategies vision improvement increase determined edge
    sound type class act order project user san ms microsoft voice video accuracy guidance insights
    meetings operation processing preparing assist staff personnel director supervisor consultant
    analyst proactive motivated reliable flexible articulate collaborative recognition
    purchase profit
    """.split()
) | {"accountable for", "accounts and"}

ALIASES = {
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "spark": "apache spark",
    "pyspark": "apache spark",
    "golang": "go",
    "postgres": "postgresql",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "google cloud": "gcp",
    "node": "node.js",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
}


def parse_skill_list(raw) -> list[str]:
    if not isinstance(raw, str):
        return []
    for parse in (json.loads, ast.literal_eval):
        try:
            items = parse(raw)
        except (ValueError, SyntaxError):
            continue
        if isinstance(items, list):
            cleaned = (" ".join(str(s).lower().split()).strip(".,;: ") for s in items)
            return [s for s in cleaned if s]
    return []


def build_skill_dictionary(skill_lists: Iterable[list[str]]) -> dict[str, str]:
    skills = {}
    for items in skill_lists:
        for raw in items:
            surface = " ".join(raw.lower().split())
            if len(surface) < 2 or surface in STOP_WORDS or surface in GENERIC:
                continue
            skills[surface] = ALIASES.get(surface, surface)
    for alias, norm in ALIASES.items():
        skills[alias] = norm
        skills.setdefault(norm, norm)
    return skills


def write_skill_dictionary(path: Path = SKILLS_PATH) -> dict[str, str]:
    cv, _, _ = load_matching()
    skills = build_skill_dictionary(cv["clean_skills"].map(parse_skill_list))
    path.write_text(json.dumps(dict(sorted(skills.items())), indent=0), encoding="utf-8")
    return skills


def load_skill_dictionary(path: Path = SKILLS_PATH) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_fit_pairs(split: str, sample: int | None = None, seed: int = 0) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(FIT_DATASET, split=split, revision=FIT_REVISION)
    df = ds.to_pandas().rename(columns={"resume_text": "resume", "job_description_text": "job"})
    df["label"] = df["label"].map(LABELS)
    if df["label"].isna().any():
        raise ValueError(f"unknown labels in {FIT_DATASET} {split}")
    df["label"] = df["label"].astype(int)
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=seed)
    return df


def load_matching() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from huggingface_hub import hf_hub_download

    def read(name: str, usecols=None) -> pd.DataFrame:
        path = hf_hub_download(MATCH_DATASET, name, repo_type="dataset", revision=MATCH_REVISION)
        return pd.read_csv(path, usecols=usecols)

    cv = read("cv.csv", usecols=lambda c: c != "embedding")
    job = read("job.csv", usecols=lambda c: c != "embedding")
    matches = read("matches.csv")
    return cv, job, matches
