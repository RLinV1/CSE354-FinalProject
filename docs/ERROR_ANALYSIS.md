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

Each pair was run once as it is and once with one edit, with the same models and settings as the app. The classifier columns use the app's trained classifier (BGE-reranker-v2-m3); the earlier DeBERTa-large classifier's answers are kept in `results.json` as `classifier_deberta_large`. The edited and original texts are in `results/error_edits/`; the numbers are in `results/error_edits/results.json`.

| Pair | Real label | Edit | Before: app | After: app | Before: classifier | After: classifier |
|---|---|---|---|---|---|---|
| 159 | No Fit | Job ad split into one line per skill | Good Fit, 91.2; 1 requirement, 1 strong | Good Fit, 90.8; 10 requirements, 9 strong, 1 partial | Good Fit (45%) | Good Fit (44%) |
| 347 | Good Fit | "100 Montgomery St. 10th Floor" replaced by "ca" in the resume | No Fit, 29.9; 2 missing | No Fit, 26.9; 2 missing | Potential Fit (70%) | Potential Fit (67%) |
| 225 | Potential Fit | Added "Built Python and SQL data pipelines on AWS Redshift." to the end of the resume | No Fit, 30.8; 6 missing | No Fit, 40.2; 2 partial, 4 missing | Good Fit (47%) | Good Fit (47%) |

What changed and what did not:

- **Pair 159:** splitting the job ad turned 1 requirement into 10, and 9 of them found a strong match. The label stayed Good Fit (90.8). The trained classifier also said Good Fit before and after (45%, 44%), the same mistake; the earlier DeBERTa-large classifier said No Fit, the real label.
- **Pair 347:** fixing the broken text did not change the label or the requirement decisions; the score fell 3 points. The trained classifier said Potential Fit both times (70%, 67%), closer to the real Good Fit than the pipeline. Skill-word overlap stayed 0: none of the job's skills (Oracle, RDBMS, data warehouse) are in the resume.
- **Pair 225:** one added line moved 2 requirements from missing to partial and raised the score by 9.4, not enough to change the label. The trained classifier did not change at all (Good Fit, 47% both times): it reads the job first and stops at 512 tokens, and this pair is 202 + 635 tokens, so the end of the resume, where the line was added, is cut off.

To re-run one pair:

```powershell
uv run ats analyze results/error_edits/pair159_resume.txt results/error_edits/pair159_job_original.txt
```

```powershell
uv run ats analyze results/error_edits/pair159_resume.txt results/error_edits/pair159_job_edited.txt
```

The other pairs use `pair347_resume_original.txt` or `pair347_resume_edited.txt` with `pair347_job.txt`, and `pair225_resume_original.txt` or `pair225_resume_edited.txt` with `pair225_job.txt`.

## 4. Hypotheses and what the tests showed

Model analysed: the app's pipeline. Each hypothesis comes from one failure type in section 1, has an example pair from section 2, and was tested with an edit in section 3.

### Hypothesis 1: matching skill words is not enough to tell the labels apart

- **Failure type:** pairs that share many skill words still get wrong labels.
- **Statistic:** pairs sharing the most skill words (overlap 0.2 to 1) are wrong 62% of the time, against 47% for pairs sharing almost none.
- **Example:** pair 159, real label No Fit. Every skill word in the job (Java, HTML, CSS, JavaScript, jQuery, JSON, XML, Bootstrap) is in the resume, and the app says Good Fit with 91.2.
- **Test:** split the job ad into one line per skill, so each skill is checked on its own.
- **Result:** 10 requirements instead of 1, 9 strong matches; still Good Fit (90.8). The resume really does list the skills, so the mistake is not how the job ad was split. Whatever makes this pair No Fit is not in the skill words. The trained classifier also said Good Fit both times (45%, 44%); the earlier DeBERTa-large classifier said No Fit.

### Hypothesis 2: some dataset labels and texts are wrong

- **Failure type:** Good Fit pairs called No Fit (47 of 119).
- **Example:** pair 347, real label Good Fit, app says No Fit (29.9). The resume text is broken: every "ca" was replaced by "100 Montgomery St. 10th Floor". The resume is a healthcare data analyst; the job wants Oracle RDBMS, SSIS, SSAS and SSRS.
- **Test:** replace "100 Montgomery St. 10th Floor" with "ca" to repair the resume.
- **Result:** still No Fit (26.9), still 2 of 2 requirements missing, skill-word overlap still 0. The broken text was not the cause. None of the job's skills are in the repaired resume either, which points at the Good Fit label itself being doubtful.

### Hypothesis 3: new evidence moves the score but not the label

- **Failure type:** Potential Fit is the hardest label (wrong 72% of the time); scores by real label overlap (medians 46.2, 48.1 and 52.2).
- **Example:** pair 225, real label Potential Fit, app says No Fit (30.8) with all 6 requirements missing. Lead data engineer job; Excel and reporting data analyst resume.
- **Test:** add one line that answers several requirements: "Built Python and SQL data pipelines on AWS Redshift."
- **Result:** 2 requirements moved from missing to partial and the score rose 9.4 points to 40.2, but the label stayed No Fit. The trained classifier did not change at all (Good Fit, 47%): it reads the job first and stops at 512 tokens, this pair is 202 + 635 tokens, so the added line at the end of the resume is never read.

### Summary

| Hypothesis | Example | Edit | Label changed? | Hypothesis held? |
|---|---|---|---|---|
| 1. Skill words are not enough | Pair 159 | Split job into one line per skill | No (Good Fit) | Yes: the skills match, yet the real label is No Fit |
| 2. Some labels and texts are wrong | Pair 347 | Repair the broken resume text | No (No Fit) | Partly: the broken text did not matter; the label looks wrong |
| 3. Evidence moves the score, not the label | Pair 225 | Add one matching resume line | No (No Fit) | Yes for the pipeline (+9.4 points, same label); the classifier never saw the line |
