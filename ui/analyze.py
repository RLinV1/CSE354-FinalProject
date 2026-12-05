import json

import pandas as pd
import streamlit as st

from ui.common import analyze_text, load_upload

INPUTS = (("resume", "Resume"), ("job", "Job description"))
STATUS_COLORS = {
    "covered": "background-color: rgba(46, 160, 67, 0.25)",
    "partial": "background-color: rgba(212, 167, 44, 0.25)",
    "missing": "background-color: rgba(248, 81, 73, 0.25)",
}


def on_upload(kind: str) -> None:
    upload = st.session_state.get(f"{kind}_file")
    if upload is None:
        st.session_state[f"{kind}_error"] = None
        return
    text, error = load_upload(upload.name, upload.getvalue())
    st.session_state[f"{kind}_error"] = error
    if text is not None:
        st.session_state[f"{kind}_text"] = text


def requirement_table(report: dict) -> pd.DataFrame:
    rows = []
    for r in report["requirements"]:
        s = r["scores"]
        rows.append(
            {
                "Status": r["status"],
                "Requirement": r["text"],
                "Evidence": r["evidence"],
                "NLI": r["nli"],
                "SBERT": s.get("bi"),
                "Cross-encoder": s.get("cross_prob"),
                "Entailment": s.get("entailment"),
                "Contradiction": s.get("contradiction"),
            }
        )
    return pd.DataFrame(rows)


def show_report(report: dict) -> None:
    counts = report["counts"]
    total = sum(counts.values())
    score_col, label_col, covered_col = st.columns([1, 1.6, 1])
    score_col.metric("Score out of 100", f"{report['overall_score']:.1f}")
    label_col.metric("Fit", report["label"])
    covered_col.metric("Requirements covered", f"{counts['covered']} of {total}")

    st.subheader("Requirements")
    st.caption(
        "Covered: NLI found supporting evidence. Partial: similar wording or a matching "
        "skill, but no proof. Missing: nothing relevant found."
    )
    table = requirement_table(report)
    if table.empty:
        st.info("No requirements were found in the job description.")
    else:
        styled = table.style.map(lambda v: STATUS_COLORS.get(v, ""), subset=["Status"]).format(
            {c: "{:.2f}" for c in ("SBERT", "Cross-encoder", "Entailment", "Contradiction")},
            na_rep="-",
        )
        st.dataframe(styled, hide_index=True, width="stretch")

    st.subheader("Missing qualifications")
    missing = report["missing_qualifications"]
    st.markdown("\n".join(f"- {m}" for m in missing) if missing else "None found.")

    with st.expander("Stage scores and extracted entities"):
        st.json(
            {
                "stage_scores": report["stage_scores"],
                "job_entities": report["job_entities"],
                "resume_entities": report["resume_entities"],
            }
        )

    st.download_button(
        "Download JSON report",
        st.session_state["report_json"],
        file_name="ats_report.json",
        mime="application/json",
    )


st.title("Resume ATS Analyzer")
st.caption(
    "CSE354 course project. Scores come from pretrained NLP models and are not a basis "
    "for real hiring decisions. Inputs stay in this session and are not saved."
)

for column, (kind, label) in zip(st.columns(2), INPUTS, strict=True):
    with column:
        st.subheader(label)
        st.file_uploader(
            f"Upload {label.lower()} (.txt or .pdf)",
            type=["txt", "pdf"],
            key=f"{kind}_file",
            on_change=on_upload,
            args=(kind,),
        )
        st.text_area(
            f"{label} text",
            key=f"{kind}_text",
            height=300,
            help="Paste text, or upload a file and fix any extraction errors here.",
        )

if st.button("Analyze", type="primary", key="analyze"):
    problems = [st.session_state.get(f"{kind}_error") for kind, _ in INPUTS]
    problems = [p for p in problems if p]
    problems += [
        f"{label} is empty. Paste text or upload a file."
        for kind, label in INPUTS
        if not st.session_state.get(f"{kind}_text", "").strip()
    ]
    if problems:
        st.session_state.pop("report", None)
        st.session_state.pop("report_json", None)
        for problem in problems:
            st.error(problem)
    else:
        with st.spinner("Analyzing. The first run loads the models and takes about 30 seconds."):
            report = analyze_text(
                st.session_state["resume_text"].strip(), st.session_state["job_text"].strip()
            )
        st.session_state["report"] = report
        st.session_state["report_json"] = json.dumps(report, indent=2)

if "report" in st.session_state:
    show_report(st.session_state["report"])
