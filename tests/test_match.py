import pytest

from ats_analyzer import match
from ats_analyzer.match import Candidate, doc_similarity, model_tag, rerank, retrieve

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def models():
    from ats_analyzer.match import load_models

    return load_models()


BULLETS = [
    "Organized the annual company picnic and holiday party",
    "Deployed services on Kubernetes clusters",
    "Wrote quarterly sales reports in Excel",
    "Answered customer phone calls",
    "Taught a weekend pottery class",
    "Painted the office break room",
    "Managed the team snack budget",
]


def test_paraphrase_is_retrieved(models):
    cands = retrieve(["Experience with container orchestration"], BULLETS, models.bi, k=5)
    assert 1 in [c.unit for c in cands[0]]


def test_resume_shorter_than_k(models):
    cands = retrieve(["Python"], BULLETS[:3], models.bi, k=5)
    assert len(cands[0]) == 3
    scores = [c.bi for c in cands[0]]
    assert scores == sorted(scores, reverse=True)


def test_rerank_keeps_both_scores_and_orders_by_cross(models):
    req = ["Experience writing Python unit tests"]
    units = [
        "Python enthusiast who reads about testing",
        "Wrote pytest unit tests for our Python services, reaching 90% coverage",
    ]
    ranked = rerank(req, units, [[Candidate(0, 0.9), Candidate(1, 0.5)]], models.cross)[0]
    assert all(c.cross is not None for c in ranked)
    assert {c.bi for c in ranked} == {0.9, 0.5}
    assert [c.cross for c in ranked] == sorted([c.cross for c in ranked], reverse=True)


@pytest.mark.xfail(strict=True, reason="BGE-reranker puts the enthusiast line above the proof")
def test_rerank_puts_proof_above_enthusiasm(models):
    req = ["Experience writing Python unit tests"]
    units = [
        "Python enthusiast who reads about testing",
        "Wrote pytest unit tests for our Python services, reaching 90% coverage",
    ]
    ranked = rerank(req, units, [[Candidate(0, 0.9), Candidate(1, 0.5)]], models.cross)[0]
    assert ranked[0].unit == 1


def test_doc_similarity_is_mean_of_maxima():
    cands = [[Candidate(0, 0.8), Candidate(1, 0.2)], [Candidate(2, -0.1)], []]
    score, maxima = doc_similarity(cands)
    assert maxima == [0.8, -0.1, None]
    assert score == pytest.approx(0.35)
    assert -1 <= score <= 1


def test_doc_similarity_with_no_candidates():
    assert doc_similarity([[]]) == (None, [None])


def _checkpoint_hashes():
    import hashlib
    from pathlib import Path

    from huggingface_hub import snapshot_download

    from ats_analyzer.match import BI_MODEL, CROSS_MODEL

    hashes = {}
    for repo in (BI_MODEL, CROSS_MODEL):
        root = Path(snapshot_download(repo, local_files_only=True))
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def test_weights_unchanged_after_pipeline_run(models):
    from pathlib import Path

    from ats_analyzer.data import load_skill_dictionary
    from ats_analyzer.extract import load_nlp
    from ats_analyzer.report import Config, analyze

    samples = Path(__file__).parent.parent / "samples"
    before = _checkpoint_hashes()
    analyze(
        (samples / "resume.txt").read_text(encoding="utf-8"),
        (samples / "job.txt").read_text(encoding="utf-8"),
        models=models,
        nlp=load_nlp(),
        skills=load_skill_dictionary(),
        cfg=Config(),
    )
    assert before
    assert _checkpoint_hashes() == before


def test_model_tag_changes_with_any_model(monkeypatch):
    tag = model_tag()
    assert tag == model_tag()
    for name in ("BI_MODEL", "CROSS_MODEL"):
        with monkeypatch.context() as m:
            m.setattr(match, name, "other/model")
            assert model_tag() != tag


def test_reranker_returns_raw_scores(monkeypatch):
    built = {}

    class Fake:
        def __init__(self, name, device=None, activation_fn=None):
            built[name] = activation_fn
            self.model = type("M", (), {"device": type("D", (), {"type": "cpu"})()})()

    monkeypatch.setattr("sentence_transformers.CrossEncoder", Fake)
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", lambda *a, **k: None)
    match.load_models.cache_clear()
    try:
        match.load_models("cpu")
    finally:
        match.load_models.cache_clear()
    assert type(built[match.CROSS_MODEL]).__name__ == "Identity"
    assert set(built) == {match.CROSS_MODEL}
    assert not hasattr(match, "NLI_MODEL")
