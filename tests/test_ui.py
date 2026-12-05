import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
ANALYZE = str(ROOT / "ui" / "analyze.py")
RESULTS = str(ROOT / "ui" / "results.py")
SAMPLES = ROOT / "samples"


def test_upload_handler_reads_text():
    from ui.common import load_upload

    assert load_upload("cv.txt", b"Python developer") == ("Python developer", None)


def test_upload_handler_reports_scanned_pdf():
    from test_documents import make_pdf

    from ui.common import load_upload

    text, error = load_upload("scan.pdf", make_pdf(None))
    assert text is None
    assert "no extractable text" in error


def test_empty_input_is_named_and_not_run():
    at = AppTest.from_file(ANALYZE, default_timeout=30).run()
    at.text_area(key="job_text").set_value("Python required")
    at.button(key="analyze").click().run()
    assert any("Resume is empty" in e.value for e in at.error)
    assert "report" not in at.session_state


def test_upload_error_blocks_analysis():
    at = AppTest.from_file(ANALYZE, default_timeout=30)
    at.session_state["resume_error"] = "scan.pdf: no extractable text; upload a text-based PDF"
    at.run()
    at.text_area(key="resume_text").set_value("something")
    at.text_area(key="job_text").set_value("Python required")
    at.button(key="analyze").click().run()
    assert any("no extractable text" in e.value for e in at.error)
    assert "report" not in at.session_state


@pytest.mark.models
def test_paste_and_analyze_matches_cli(tmp_path):
    from ats_analyzer.cli import main
    from ats_analyzer.documents import read_document

    # Feed the app exactly what the CLI reads: the trained classifier sees the raw text, and
    # stripping the trailing newline shifts its probabilities slightly.
    resume = read_document(SAMPLES / "resume.txt")
    job = read_document(SAMPLES / "job.txt")
    at = AppTest.from_file(ANALYZE, default_timeout=180).run()
    at.text_area(key="resume_text").set_value(resume)
    at.text_area(key="job_text").set_value(job)
    at.button(key="analyze").click().run()
    assert not at.exception
    report = at.session_state["report"]
    assert any(report["label"] in m.value or report["label"] in str(m.label) for m in at.metric)
    assert len(at.dataframe) >= 1
    out = tmp_path / "cli.json"
    assert (
        main(["analyze", str(SAMPLES / "resume.txt"), str(SAMPLES / "job.txt"), "--out", str(out)])
        == 0
    )
    assert json.loads(at.session_state["report_json"]) == json.loads(
        out.read_text(encoding="utf-8")
    )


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
        (folder / "synthetic_pairs.csv").write_text(
            "resume,job,expected_label,predicted_label,score,correct\n"
            "a.txt,j.txt,Good Fit,Good Fit,80,True\n"
            "b.txt,j.txt,No Fit,Potential Fit,45,False\n",
            encoding="utf-8",
        )
        (folder / "synthetic_requirements.csv").write_text(
            "resume,requirement,expected_status,predicted_status,evidence,correct\n"
            "a.txt,Python,covered,covered,Wrote Python,True\n"
            "b.txt,Python,missing,partial,Baked bread,False\n",
            encoding="utf-8",
        )
        meta["synthetic"] = {
            "pair_accuracy": 0.5,
            "requirement_accuracy": 0.5,
            "covered_detection_accuracy": 1.0,
            "pairs": 2,
            "requirements": 2,
        }
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def charts(at) -> int:
    return sum(len(at.get(kind)) for kind in ("arrow_vega_lite_chart", "vega_lite_chart"))


def test_results_page_headline_compares_with_baselines(tmp_path, monkeypatch):
    write_results(tmp_path)
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(RESULTS, default_timeout=30).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert {"Accuracy", "Macro-F1", "ROC-AUC", "Spearman"} <= set(labels)
    accuracy = next(m for m in at.metric if m.label == "Accuracy")
    assert accuracy.value == "60%"
    text = " ".join(m.value for m in at.markdown)
    assert "50%" in text and "coin flip" in text


def test_results_page_shows_comparison_confusion_and_synthetic(tmp_path, monkeypatch):
    write_results(tmp_path)
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(RESULTS, default_timeout=30).run()
    assert not at.exception
    assert charts(at) == 2
    shapes = [d.value.shape[0] for d in at.dataframe]
    assert 4 in shapes
    assert 2 in shapes
    assert any("Synthetic" in h.value for h in at.subheader)


def test_results_page_works_without_optional_files(tmp_path, monkeypatch):
    write_results(tmp_path, full=False)
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(RESULTS, default_timeout=30).run()
    assert not at.exception
    assert charts(at) >= 1


def test_results_page_without_results(tmp_path, monkeypatch):
    monkeypatch.setenv("ATS_RESULTS_DIR", str(tmp_path / "missing"))
    at = AppTest.from_file(RESULTS, default_timeout=30).run()
    assert not at.exception
    assert any("ats evaluate" in i.value for i in at.info)
    assert len(at.dataframe) == 0
