import json

import altair as alt
import pandas as pd
import streamlit as st

from ui.common import results_dir

NAMES = {
    "keyword_overlap": "spaCy keyword overlap",
    "sbert_document": "SBERT, whole document",
    "sbert_requirements": "SBERT, per requirement",
    "cross_requirements": "Cross-encoder",
    "nli_coverage": "NLI evidence",
    "combined": "Combined (final model)",
    "random_baseline": "Baseline: random guess",
    "majority_class": "Baseline: always most common label",
}
METRICS = {
    "accuracy": ("Accuracy", "Share of test pairs given the right label."),
    "macro_f1": (
        "Macro-F1",
        "Accuracy that counts all three labels equally, so guessing the common label scores low.",
    ),
    "roc_auc": (
        "ROC-AUC",
        "Given one Good Fit and one No Fit pair, how often the Good Fit gets the higher score.",
    ),
    "spearman": ("Spearman", "How well the score order follows No Fit < Potential < Good Fit."),
}
GUIDE = pd.DataFrame(
    [
        [
            "Accuracy",
            "Right label out of three",
            "about 33% random; the share of the most common label if it always guesses that",
            "100%",
        ],
        ["Macro-F1", "Accuracy that weights each label equally", "about 0.33", "1.0"],
        ["ROC-AUC", "Ranks a Good Fit above a No Fit", "0.5 (coin flip)", "1.0"],
        ["Spearman", "Score order matches label order", "0", "1.0"],
    ],
    columns=["Metric", "Measures", "Chance level", "Perfect"],
)
CHANCE = {"accuracy": None, "macro_f1": 1 / 3, "roc_auc": 0.5, "spearman": 0.0}


def pct(value: float) -> str:
    return f"{value:.0%}"


def num(value) -> str:
    return "-" if pd.isna(value) else f"{value:.2f}"


def read_csv(name: str) -> pd.DataFrame | None:
    path = folder / name
    return pd.read_csv(path) if path.exists() else None


def headline(primary: pd.DataFrame, meta: dict) -> None:
    rows = primary.set_index("scorer")
    final = rows.loc["combined"] if "combined" in rows.index else rows.iloc[-1]
    majority = rows.loc["majority_class"] if "majority_class" in rows.index else None
    random = rows.loc["random_baseline"] if "random_baseline" in rows.index else None

    st.subheader("How good is the final model?")
    cols = st.columns(4)
    if "accuracy" in rows.columns:
        cols[0].metric(
            "Accuracy",
            pct(final["accuracy"]),
            f"{(final['accuracy'] - majority['accuracy']) * 100:+.0f} pts vs always guessing"
            if majority is not None
            else None,
        )
    cols[1].metric(
        "Macro-F1",
        num(final["macro_f1"]),
        f"{final['macro_f1'] - random['macro_f1']:+.2f} vs random" if random is not None else None,
    )
    cols[2].metric("ROC-AUC", num(final["roc_auc"]), f"{final['roc_auc'] - 0.5:+.2f} vs coin flip")
    cols[3].metric("Spearman", num(final["spearman"]), f"{final['spearman']:+.2f} vs no relation")

    n = meta.get("sample_size", "?")
    lines = []
    if "accuracy" in rows.columns and majority is not None:
        lines.append(
            f"- On **{n} held-out test pairs**, the model gives the right label "
            f"**{pct(final['accuracy'])}** of the time. Always guessing the most common label "
            f"gets {pct(majority['accuracy'])}."
            + (
                " That baseline never predicts Potential or Good Fit, so it says nothing about "
                "fit; macro-F1 below is the fairer comparison."
                if final["accuracy"] < majority["accuracy"]
                else ""
            )
        )
    lines.append(
        f"- Shown one Good Fit and one No Fit pair, it scores the Good Fit higher "
        f"**{pct(final['roc_auc'])}** of the time. 50% would be a coin flip."
    )
    if random is not None:
        lines.append(
            f"- Macro-F1 is **{num(final['macro_f1'])}** against {num(random['macro_f1'])} for "
            "random guessing. It is the fairest single number because the labels are unbalanced."
        )
    st.markdown("\n".join(lines))
    with st.expander("What do these numbers mean?"):
        st.dataframe(GUIDE, hide_index=True, width="stretch")
        st.caption(
            "Thresholds that turn scores into labels were picked on the train split only, so "
            "every number here comes from pairs the model never tuned on."
        )


def comparison(primary: pd.DataFrame) -> None:
    st.subheader("Which model adds the most?")
    st.caption(
        "Each pipeline stage scored on its own, on the same test pairs. Grey bars are baselines."
    )
    table = primary.assign(model=primary["scorer"].map(NAMES).fillna(primary["scorer"]))
    available = [m for m in METRICS if m in table.columns]
    metric = st.radio(
        "Metric",
        available,
        format_func=lambda m: METRICS[m][0],
        horizontal=True,
        key="metric",
    )
    st.caption(METRICS[metric][1])
    table["kind"] = table["scorer"].map(
        lambda s: "baseline" if s in ("random_baseline", "majority_class") else "model"
    )
    bars = (
        alt.Chart(table)
        .mark_bar()
        .encode(
            x=alt.X(f"{metric}:Q", title=METRICS[metric][0]),
            y=alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["model", "baseline"], range=["#4c78a8", "#9d9d9d"]),
                legend=None,
            ),
            tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".3f")],
        )
    )
    layers = [bars]
    if CHANCE.get(metric) is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"x": [CHANCE[metric]]}))
            .mark_rule(strokeDash=[4, 4], color="#d62728")
            .encode(x="x:Q")
        )
    st.altair_chart(alt.layer(*layers), width="stretch")
    shown = table[["model", *available]].copy()
    st.dataframe(
        shown.style.format({m: "{:.3f}" for m in available}, na_rep="-"),
        hide_index=True,
        width="stretch",
    )


def confusion_section(confusion: pd.DataFrame) -> None:
    st.subheader("Where does it go wrong?")
    st.caption(
        "Rows are the true labels, columns are what the final model predicted. The diagonal is "
        "correct."
    )
    long = confusion.melt(id_vars="actual", var_name="predicted", value_name="pairs")
    order = list(confusion.columns[1:])
    base = alt.Chart(long, height=260).encode(
        x=alt.X("predicted:N", sort=order, title="Predicted", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:N", sort=order, title="Actual", axis=alt.Axis(labelLimit=200)),
    )
    heat = base.mark_rect().encode(
        color=alt.Color("pairs:Q", scale=alt.Scale(scheme="blues"), legend=None)
    )
    text = base.mark_text(fontSize=16).encode(text="pairs:Q")
    st.altair_chart(heat + text, width="stretch")
    totals = confusion.set_index("actual")
    recall = [
        f"{label}: {totals.loc[label, label] / totals.loc[label].sum():.0%}"
        for label in order
        if totals.loc[label].sum()
    ]
    st.markdown("Share of each true label caught correctly: " + ", ".join(recall) + ".")


def synthetic_section(pairs: pd.DataFrame, reqs: pd.DataFrame | None, summary: dict) -> None:
    st.subheader("Synthetic resumes with known answers")
    st.caption(
        "Five job descriptions with a good, a potential, and a no-fit resume each, written for "
        "this project with the expected label and the expected status of every requirement. "
        "They are in samples/synthetic, so you can also try them on the Analyze page."
    )
    cols = st.columns(3)
    cols[0].metric(
        "Pairs labeled right",
        f"{int(round(summary.get('pair_accuracy', 0) * len(pairs)))} of {len(pairs)}",
    )
    if summary:
        cols[1].metric("Requirement status right", pct(summary["requirement_accuracy"]))
        cols[2].metric("Covered vs not covered right", pct(summary["covered_detection_accuracy"]))
    shown = pairs.assign(result=pairs["correct"].map({True: "right", False: "wrong"}))
    st.dataframe(
        shown[["resume", "expected_label", "predicted_label", "score", "result"]],
        hide_index=True,
        width="stretch",
    )
    if reqs is not None:
        table = pd.crosstab(reqs["expected_status"], reqs["predicted_status"])
        table.index.name = "expected"
        st.markdown("**Requirement status: expected (rows) vs predicted (columns)**")
        st.dataframe(table, width="stretch")
        with st.expander("Every requirement with its evidence"):
            st.dataframe(reqs.drop(columns=["correct"]), hide_index=True, width="stretch")


st.title("Model results")
folder = results_dir()
primary = read_csv("primary.csv")
if primary is None:
    st.info("No evaluation results yet. Run `ats evaluate` first, then reload this page.")
    st.stop()

meta_path = folder / "metadata.json"
meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
st.caption(
    f"Run {meta.get('date', '?')} on {meta.get('sample_size', '?')} test pairs from "
    "cnamuangtoun/resume-job-description-fit, seed "
    f"{meta.get('seed', '?')}."
)

headline(primary, meta)
comparison(primary)

confusion = read_csv("confusion.csv")
if confusion is not None:
    confusion_section(confusion)

synthetic_pairs = read_csv("synthetic_pairs.csv")
if synthetic_pairs is not None:
    synthetic_section(
        synthetic_pairs, read_csv("synthetic_requirements.csv"), meta.get("synthetic", {})
    )

st.subheader("Other checks")
for name, title, note in (
    ("hypothesis_forms.csv", "NLI hypothesis wording", "Raw requirement text vs. a template."),
    (
        "secondary.csv",
        "Ranking candidates per job (NDCG@10)",
        "Partly circular: this dataset's scores were built from embeddings and skill overlap.",
    ),
    (
        "extraction.csv",
        "Skill extraction vs. job.csv skills",
        "Silver labels: the reference skills were machine-extracted.",
    ),
    ("gold.csv", "Hand-labeled requirement pairs", None),
):
    table = read_csv(name)
    if table is not None:
        with st.expander(title):
            if note:
                st.caption(note)
            st.dataframe(table, hide_index=True, width="stretch")

if meta:
    with st.expander("Run details"):
        st.json(meta)
