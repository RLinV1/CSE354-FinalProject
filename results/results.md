# Evaluation results

Run 2026-12-06, seed 0, 426 test pairs, 755 train pairs.

## Primary benchmark (resume-job fit)

| scorer | accuracy | spearman | roc_auc | macro_f1 |
|---|---|---|---|---|
| keyword_overlap | 0.4343 | 0.1629 | 0.6049 | 0.3859 |
| sbert_document | 0.4507 | 0.1655 | 0.6079 | 0.3572 |
| sbert_requirements | 0.3944 | 0.047 | 0.5302 | 0.333 |
| cross_requirements | 0.4014 | 0.1764 | 0.6177 | 0.3813 |
| strong_matches | 0.4437 | 0.0517 | 0.5262 | 0.3173 |
| combined | 0.4272 | 0.2338 | 0.6601 | 0.4043 |
| random_baseline | 0.3052 | -0.0628 | 0.4646 | 0.2946 |
| majority_class | 0.4648 | nan | 0.5 | 0.2115 |

## Confusion matrix (combined scorer, test split)

| actual | No Fit | Potential Fit | Good Fit |
|---|---|---|---|
| No Fit | 102 | 57 | 39 |
| Potential Fit | 44 | 33 | 32 |
| Good Fit | 48 | 24 | 47 |

## Skill extraction vs job.csv clean_skills (silver)

| precision | recall | f1 | jobs |
|---|---|---|---|
| 0.1234 | 0.2214 | 0.1585 | 1167 |
