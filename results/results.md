# Evaluation results

Run 2026-12-06, seed 0, 426 test pairs, 755 train pairs.

## Primary benchmark (resume-job fit)

| scorer | accuracy | spearman | roc_auc | macro_f1 | precision | recall |
|---|---|---|---|---|---|---|
| keyword_overlap | 0.4108 | 0.1922 | 0.6269 | 0.3761 | 0.3851 | 0.3898 |
| sbert_document | 0.4507 | 0.1655 | 0.6079 | 0.3572 | 0.3982 | 0.3769 |
| sbert_requirements | 0.3826 | 0.0365 | 0.522 | 0.3256 | 0.3346 | 0.3359 |
| cross_requirements | 0.3944 | 0.1797 | 0.62 | 0.3731 | 0.3777 | 0.3735 |
| strong_matches | 0.446 | 0.0583 | 0.5291 | 0.3192 | 0.3735 | 0.3542 |
| combined | 0.4343 | 0.2551 | 0.6763 | 0.4048 | 0.4059 | 0.4041 |
| random_baseline | 0.3052 | -0.0628 | 0.4646 | 0.2946 | 0.2975 | 0.2967 |
| majority_class | 0.4648 | nan | 0.5 | 0.2115 | 0.1549 | 0.3333 |

## Confusion matrix (combined scorer, test split)

| actual | No Fit | Potential Fit | Good Fit |
|---|---|---|---|
| No Fit | 109 | 52 | 37 |
| Potential Fit | 50 | 30 | 29 |
| Good Fit | 47 | 26 | 46 |

## Skill extraction vs job.csv clean_skills (silver)

| precision | recall | f1 | jobs |
|---|---|---|---|
| 0.1596 | 0.2206 | 0.1852 | 1167 |
