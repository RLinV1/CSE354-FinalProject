import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_documents import make_pdf

from ats_analyzer import api

SAMPLES = Path(__file__).parent.parent / "samples"
EMPTY_RESUME = "Resume is empty. Paste text or upload a file."
EMPTY_JOB = "Job description is empty. Paste text or upload a file."

PRIMARY_CSV = """scorer,accuracy,spearman,roc_auc,macro_f1
keyword_overlap,0.45,0.2,0.6,0.4
combined,0.6,0.4,0.75,0.5
random_baseline,0.34,0.01,0.5,0.33
majority_class,0.5,,0.5,0.22
"""


def write_results(folder: Path, full: bool = True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "primary.csv").write_text(PRIMARY_CSV, encoding="utf-8")
    meta = {"sample_size": 200, "seed": 0, "date": "2026-12-01", "models": {}}
    if full:
        (folder / "confusion.csv").write_text(
            "actual,No Fit,Potential Fit,Good Fit\n"
            "No Fit,80,10,10\n"
            "Potential Fit,20,20,10\n"
            "Good Fit,10,10,30\n",
            encoding="utf-8",
        )
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def client():
    return TestClient(api.app)


@pytest.fixture
def fake_analyze(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "resources", lambda: ("models", "nlp", {"python": "python"}, "cfg"))

    def analyze(resume, job, *, models, nlp, skills, cfg):
        calls.append((resume, job, models, nlp, skills, cfg))
        return {
            "overall_score": 55.0,
            "label": "Potential Fit",
            "stage_scores": {"sbert_document": math.nan, "cross_requirements": math.inf},
            "trained_fit": None,
        }

    monkeypatch.setattr(api, "analyze", analyze)
    return calls


def test_health_reports_classifier_and_device(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path))
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["classifier"] is False
    assert body["device"] in ("cuda", "cpu")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert client.get("/api/health").json()["classifier"] is True


def test_document_upload_reads_text(client):
    res = client.post("/api/document", files={"file": ("cv.txt", b"  Python developer \n")})
    assert res.status_code == 200
    assert res.json() == {"text": "Python developer"}


def test_document_upload_reads_pdf(client):
    pdf = make_pdf("Kubernetes engineer")
    res = client.post("/api/document", files={"file": ("cv.pdf", pdf, "application/pdf")})
    assert res.status_code == 200
    assert "Kubernetes engineer" in res.json()["text"]


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("scan.pdf", make_pdf(None), "no extractable text"),
        ("empty.txt", b"   ", "file is empty"),
        ("cv.docx", b"data", "unsupported file type .docx"),
    ],
)
def test_document_upload_errors_are_400(client, name, data, message):
    res = client.post("/api/document", files={"file": (name, data)})
    assert res.status_code == 400
    assert message in res.json()["detail"]


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"resume": "  \n", "job": "Python required"}, EMPTY_RESUME),
        ({"resume": "Python dev", "job": "\t"}, EMPTY_JOB),
        ({"resume": "", "job": ""}, EMPTY_RESUME),
    ],
)
def test_analyze_rejects_blank_input(client, fake_analyze, body, detail):
    res = client.post("/api/analyze", json=body)
    assert res.status_code == 400
    assert res.json() == {"detail": detail}
    assert fake_analyze == []


def test_analyze_returns_report_with_nan_as_null(client, fake_analyze):
    res = client.post("/api/analyze", json={"resume": "Python dev", "job": "Python required"})
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "Potential Fit"
    assert body["stage_scores"] == {"sbert_document": None, "cross_requirements": None}
    assert body["trained_fit"] is None
    assert "NaN" not in res.text and "Infinity" not in res.text
    assert fake_analyze == [
        ("Python dev", "Python required", "models", "nlp", {"python": "python"}, "cfg")
    ]


def test_results_returns_tables_as_rows(client, monkeypatch, tmp_path):
    write_results(tmp_path)
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    res = client.get("/api/results")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert body["metadata"]["sample_size"] == 200
    assert [r["scorer"] for r in body["primary"]] == [
        "keyword_overlap",
        "combined",
        "random_baseline",
        "majority_class",
    ]
    assert body["primary"][3]["spearman"] is None
    assert body["confusion"][0] == {
        "actual": "No Fit",
        "No Fit": 80,
        "Potential Fit": 10,
        "Good Fit": 10,
    }
    assert "synthetic_pairs" not in body
    assert "synthetic_requirements" not in body
    assert body["extraction"] is None


def test_results_serve_the_cutoff_grid_and_the_app_classifiers_confusion(
    client, monkeypatch, tmp_path
):
    from ats_analyzer.experiments import save_experiment

    write_results(tmp_path)
    (tmp_path / "tuning_grid.csv").write_text(
        "cover,partial,train_macro_f1,test_macro_f1\n0.5,0.3,0.46,0.405\n", encoding="utf-8"
    )
    matrix = [{"actual": "No Fit", "No Fit": 3, "Potential Fit": 1, "Good Fit": 0}]
    save_experiment(tmp_path / "no_overlap", "finetune_bge_reranker", {"confusion": matrix})
    save_experiment(tmp_path / "no_overlap", "finetune_deberta", {"confusion": []})
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path / "fit-bge-reranker-no-overlap"))
    body = client.get("/api/results").json()
    assert body["tuning_grid"] == [
        {"cover": 0.5, "partial": 0.3, "train_macro_f1": 0.46, "test_macro_f1": 0.405}
    ]
    assert body["classifier_confusion"] == matrix


def test_results_have_no_classifier_confusion_without_its_record(client, monkeypatch, tmp_path):
    write_results(tmp_path)
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path / "fit-bge-reranker-no-overlap"))
    assert client.get("/api/results").json()["classifier_confusion"] is None


def test_results_unavailable_without_primary(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path / "missing"))
    body = client.get("/api/results").json()
    assert body == {
        "available": False,
        "metadata": None,
        "primary": None,
        "confusion": None,
        "extraction": None,
        "tuning_grid": None,
        "classifier_confusion": None,
    }


def test_experiments_lists_records_histories_and_reference(client, monkeypatch, tmp_path):
    from ats_analyzer.experiments import save_experiment

    write_results(tmp_path)
    old = tmp_path / "experiments"
    fair = tmp_path / "no_overlap"
    save_experiment(old, "tfidf_both", {"test": {"macro_f1": 0.44}})
    save_experiment(old, "finetune_modernbert_nli", {"test": {"macro_f1": 0.456}})
    save_experiment(fair, "tfidf_both", {"test": {"macro_f1": 0.4, "roc_auc": math.nan}})
    save_experiment(
        fair,
        "finetune_deberta",
        {
            "test": {"macro_f1": 0.6},
            "training": {"history": [{"epoch": 1, "macro_f1": 0.5}, {"epoch": 2, "macro_f1": 0.6}]},
        },
    )
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    res = client.get("/api/experiments")
    assert res.status_code == 200
    body = res.json()
    rows = {r["name"]: r for r in body["experiments"]}
    assert set(rows) == {"tfidf_both", "finetune_deberta"}
    assert rows["tfidf_both"]["macro_f1"] == 0.4
    assert rows["tfidf_both"]["roc_auc"] is None
    assert rows["finetune_deberta"]["roc_auc"] is None
    assert {r["name"]: r["macro_f1"] for r in body["old_split"]} == {
        "tfidf_both": 0.44,
        "finetune_modernbert_nli": 0.456,
    }
    assert body["histories"] == [
        {"name": "finetune_deberta", "epoch": 1, "macro_f1": 0.5},
        {"name": "finetune_deberta", "epoch": 2, "macro_f1": 0.6},
    ]
    assert [r["scorer"] for r in body["reference"]] == [
        "random_baseline",
        "majority_class",
    ]
    assert body["skills"] == []


def test_experiments_empty_without_results(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path / "no-model"))
    assert client.get("/api/experiments").json() == {
        "experiments": [],
        "old_split": [],
        "histories": [],
        "reference": [],
        "skills": [],
        "in_app": [],
    }


def test_experiments_name_the_classifier_and_pipeline_the_app_runs(client, monkeypatch, tmp_path):
    monkeypatch.setenv("ATS_MODEL_DIR", str(tmp_path / "fit-bge-reranker-no-overlap"))
    assert client.get("/api/experiments").json()["in_app"] == [
        "finetune_bge_reranker",
        "pipeline_minilm",
    ]


def test_presets_serve_the_synthetic_pairs(client):
    res = client.get("/api/presets")
    assert res.status_code == 200
    body = res.json()

    def text(folder, name):
        return (SAMPLES / "synthetic" / folder / name).read_text(encoding="utf-8").strip()

    assert [j["id"] for j in body["jobs"]] == [
        "data_engineer",
        "registered_nurse",
        "marketing_manager",
        "staff_accountant",
        "frontend_developer",
    ]
    assert body["jobs"][0]["title"] == "Data Engineer"
    assert body["jobs"][0]["text"] == text("jobs", "data_engineer.txt")
    assert len(body["resumes"]) == 15
    assert body["resumes"][0] == {
        "id": "data_engineer_good",
        "title": "Priya Raman",
        "job": "data_engineer",
        "label": "Good Fit",
        "text": text("resumes", "data_engineer_good.txt"),
    }
    assert {r["label"] for r in body["resumes"]} == {"Good Fit", "Potential Fit", "No Fit"}


def test_root_hints_when_frontend_not_built(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DIST", tmp_path / "dist")
    res = client.get("/")
    assert res.status_code == 200
    assert "api" in json.dumps(res.json()).lower()


def test_serves_built_frontend_with_spa_fallback(client, monkeypatch, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
    (dist / "assets" / "main.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    monkeypatch.setattr(api, "DIST", dist)
    assert client.get("/").text == "<html>app</html>"
    assert client.get("/assets/main.js").text == "console.log(1)"
    assert client.get("/results/deep/link").text == "<html>app</html>"
    assert client.get("/experiments").headers["cache-control"] == "no-cache"
    assert "secret" not in client.get("/..%2Fsecret.txt").text
    missing = client.get("/api/nope")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Not Found"}


def test_cors_allows_vite_dev_server(client):
    res = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert res.headers["access-control-allow-origin"] == "http://localhost:5173"


@pytest.mark.models
def test_analyze_real_models_on_samples(client):
    body = {
        "resume": (SAMPLES / "resume.txt").read_text(encoding="utf-8"),
        "job": (SAMPLES / "job.txt").read_text(encoding="utf-8"),
    }
    res = client.post("/api/analyze", json=body)
    assert res.status_code == 200
    report = res.json()
    assert 0 <= report["overall_score"] <= 100
    assert report["label"] in ("No Fit", "Potential Fit", "Good Fit")
    assert "Experience with AWS and Terraform" in [r["text"] for r in report["requirements"]]
    assert "trained_fit" in report
    if report["trained_fit"] is not None:
        assert set(report["trained_fit"]["probabilities"]) == {
            "No Fit",
            "Potential Fit",
            "Good Fit",
        }
