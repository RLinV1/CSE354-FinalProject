# Evaluation results

Run 2026-12-01, seed 0, 1759 test pairs, 1000 train pairs.

## Primary benchmark (resume-job fit)

| scorer | accuracy | spearman | roc_auc | macro_f1 |
|---|---|---|---|---|
| keyword_overlap | 0.4088 | 0.1312 | 0.5789 | 0.3613 |
| sbert_document | 0.4019 | 0.1078 | 0.5549 | 0.3413 |
| sbert_requirements | 0.3974 | 0.072 | 0.5354 | 0.344 |
| cross_requirements | 0.3798 | 0.0725 | 0.5412 | 0.3551 |
| nli_coverage | 0.4053 | 0.04 | 0.5308 | 0.3326 |
| combined | 0.4269 | 0.1415 | 0.5919 | 0.3869 |
| random_baseline | 0.3968 | -0.0132 | 0.4846 | 0.3008 |
| majority_class | 0.4872 | nan | 0.5 | 0.2184 |

## Confusion matrix (combined scorer, test split)

| actual | No Fit | Potential Fit | Good Fit |
|---|---|---|---|
| No Fit | 462 | 163 | 232 |
| Potential Fit | 190 | 95 | 159 |
| Good Fit | 190 | 74 | 194 |

## Synthetic pairs with known answers

| pair_accuracy | requirement_accuracy | covered_detection_accuracy | pairs | requirements |
|---|---|---|---|---|
| 0.7333 | 0.6222 | 0.7 | 15 | 90 |

## NLI hypothesis forms

| scorer | accuracy | spearman | roc_auc | macro_f1 | hypothesis_form |
|---|---|---|---|---|---|
| nli_coverage | 0.4053 | 0.04 | 0.5308 | 0.3326 | raw |
| combined | 0.4269 | 0.1415 | 0.5919 | 0.3869 | raw |
| nli_coverage | 0.3667 | 0.0705 | 0.5531 | 0.3101 | template |
| combined | 0.3991 | 0.1235 | 0.5817 | 0.3722 | template |

## Secondary benchmark (NDCG@10, partly circular)

| scorer | ndcg@10 | jobs |
|---|---|---|
| keyword_overlap | 0.9636 | 50 |
| sbert_document | 0.9639 | 50 |
| sbert_requirements | 0.9659 | 50 |
| cross_requirements | 0.9666 | 50 |
| nli_coverage | 0.9621 | 50 |
| combined | 0.964 | 50 |

## Skill extraction vs job.csv clean_skills (silver)

| precision | recall | f1 | jobs |
|---|---|---|---|
| 0.1234 | 0.2214 | 0.1585 | 1167 |
