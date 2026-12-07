import pandas as pd
import pytest
from test_report import CFG, make_raw

from ats_analyzer.errors import error_groups, error_rows


def test_error_rows_record_each_pair_with_its_answer_and_shape():
    raw = make_raw()
    raw.resume_words, raw.job_words = 120, 40
    pairs = pd.DataFrame({"label": [2], "resume": ["r"], "job": ["j"]})
    [row] = error_rows([raw], pairs, CFG).to_dict("records")
    assert row["actual"] == "Good Fit"
    assert row["predicted"] in ("No Fit", "Potential Fit", "Good Fit")
    assert row["correct"] == (row["predicted"] == "Good Fit")
    assert (row["requirements"], row["resume_words"], row["job_words"]) == (2, 120, 40)
    assert row["strong"] + row["partial"] + row["missing"] == 2


def test_error_groups_give_the_error_rate_per_bucket():
    rows = pd.DataFrame(
        {
            "actual": ["No Fit", "No Fit", "Good Fit", "Good Fit"],
            "correct": [True, True, False, True],
            "requirements": [1, 2, 10, 20],
            "resume_words": [100, 200, 300, 400],
            "job_words": [50, 60, 70, 80],
            "keyword_overlap": [0.0, 0.1, 0.5, 0.9],
        }
    )
    groups = error_groups(rows, buckets=2)
    by_label = groups[groups["feature"] == "actual"].set_index("group")
    assert by_label.loc["Good Fit", "error_rate"] == pytest.approx(0.5)
    assert by_label.loc["No Fit", "pairs"] == 2
    assert set(groups["feature"]) == {
        "actual",
        "requirements",
        "resume_words",
        "job_words",
        "keyword_overlap",
    }
