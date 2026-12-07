# Error analysis: what was run and what came out

A record of the error-analysis step for the app's pipeline (Experiment 1: MiniLM, MiniLM, learned step 5 with length). Every number here comes from the files and commands listed, so it can be re-run.

## 1. Where the pipeline goes wrong

```powershell
uv run ats errors --no-overlap
```

Runs the app's pipeline on the 426 fair-split test pairs and writes:

- `results/errors.csv`: one row per pair: real label, app's label, score, requirements found (strong, partial, missing), skill-word overlap, resume and job length.
- `results/error_groups.csv`: error rate by real label and by thirds of each measure.

Accuracy: 185 of 426 right (43%).

**Real label vs app's label** (rows: real, columns: app):

| Real \ App | No Fit | Potential Fit | Good Fit |
|---|---|---|---|
| No Fit (198) | **109** | 52 | 37 |
| Potential Fit (109) | 50 | **30** | 29 |
| Good Fit (119) | 47 | 26 | **46** |

**Error rate by group** (`results/error_groups.csv`):

| Group | Pairs | Wrong |
|---|---|---|
| Real label No Fit | 198 | 45% |
| Real label Potential Fit | 109 | 72% |
| Real label Good Fit | 119 | 61% |
| Skill-word overlap 0 to 0.07 | 142 | 47% |
| Skill-word overlap 0.07 to 0.2 | 150 | 61% |
| Skill-word overlap 0.2 to 1 | 134 | 62% |
| Requirements found 1 to 6 | 157 | 58% |
| Requirements found 6 to 15 | 133 | 55% |
| Requirements found 15 to 32 | 136 | 57% |
| Resume 186 to 527 words | 154 | 58% |
| Resume 527 to 688 words | 132 | 59% |
| Resume 688 to 2,130 words | 140 | 53% |
| Job 33 to 229 words | 146 | 60% |
| Job 229 to 516 words | 138 | 50% |
| Job 516 to 1,250 words | 142 | 60% |

**Score by real label:**

| Real label | Median score | Lowest | Highest |
|---|---|---|---|
| No Fit | 46.2 | 20.5 | 91.2 |
| Potential Fit | 48.1 | 29.7 | 76.3 |
| Good Fit | 52.2 | 29.9 | 75.2 |

## 2. Example pairs

Three wrong pairs, one per kind of mistake, with the app's decision for every requirement and the full job and resume text: [results/error_examples.md](../results/error_examples.md).

| Pair | Real label | App's label | Score | Requirements found | What stands out in the text |
|---|---|---|---|---|---|
| 159 | No Fit | Good Fit | 91.2 | 1 (1 strong) | 33-word job ad with no line breaks became one requirement; every skill word in the job is in the resume |
| 347 | Good Fit | No Fit | 29.9 | 2 (2 missing) | 57-word job ad; in the resume every "ca" was replaced by "100 Montgomery St. 10th Floor" (for example "Dedi100 Montgomery St. 10th Floorted") |
| 225 | Potential Fit | No Fit | 30.8 | 6 (6 missing) | Lead data engineer job (8 to 10 years, Python, SQL, AWS); resume is an Excel and reporting data analyst; sentences run together ("Lead Data EngineerLocation:") |

## 3. Edit tests

Each pair was run once as it is and once with one edit, with the same models and settings as the app. The edited and original texts are in `results/error_edits/`; the numbers are in `results/error_edits/results.json`.

| Pair | Real label | Edit | Before: app | After: app | Before: classifier | After: classifier |
|---|---|---|---|---|---|---|
| 159 | No Fit | Job ad split into one line per skill | Good Fit, 91.2; 1 requirement, 1 strong | Good Fit, 90.8; 10 requirements, 9 strong, 1 partial | No Fit (60%) | No Fit (46%) |
| 347 | Good Fit | "100 Montgomery St. 10th Floor" replaced by "ca" in the resume | No Fit, 29.9; 2 missing | No Fit, 26.9; 2 missing | Potential Fit (41%) | No Fit (44%) |
| 225 | Potential Fit | Added "Built Python and SQL data pipelines on AWS Redshift." to the end of the resume | No Fit, 30.8; 6 missing | No Fit, 40.2; 2 partial, 4 missing | No Fit (72%) | No Fit (72%) |

What changed and what did not:

- **Pair 159:** splitting the job ad turned 1 requirement into 10, and 9 of them found a strong match. The label stayed Good Fit (90.8). The trained classifier said No Fit before and after, which is the real label.
- **Pair 347:** fixing the broken text did not change the label or the requirement decisions; the score fell 3 points. Skill-word overlap stayed 0: none of the job's skills (Oracle, RDBMS, data warehouse) are in the resume.
- **Pair 225:** one added line moved 2 requirements from missing to partial and raised the score by 9.4, not enough to change the label. The trained classifier did not change at all: it reads the job first and stops at 512 tokens, and this pair is 161 + 519 tokens, so the end of the resume, where the line was added, is cut off.

To re-run one pair:

```powershell
uv run ats analyze results/error_edits/pair159_resume.txt results/error_edits/pair159_job_original.txt
```

```powershell
uv run ats analyze results/error_edits/pair159_resume.txt results/error_edits/pair159_job_edited.txt
```

The other pairs use `pair347_resume_original.txt` or `pair347_resume_edited.txt` with `pair347_job.txt`, and `pair225_resume_original.txt` or `pair225_resume_edited.txt` with `pair225_job.txt`.
