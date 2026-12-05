# Evaluation results

Run 2026-12-05, seed 0, 1759 test pairs, 1000 train pairs.

## Primary benchmark (resume-job fit)

| scorer | accuracy | spearman | roc_auc | macro_f1 |
|---|---|---|---|---|
| keyword_overlap | 0.4105 | 0.1177 | 0.5706 | 0.3699 |
| sbert_document | 0.4065 | 0.1885 | 0.608 | 0.3607 |
| sbert_requirements | 0.3991 | 0.0888 | 0.5409 | 0.3414 |
| cross_requirements | 0.4287 | 0.1433 | 0.5814 | 0.3776 |
| nli_coverage | 0.3655 | 0.0014 | 0.4929 | 0.3283 |
| combined | 0.3832 | 0.0844 | 0.5393 | 0.3611 |
| random_baseline | 0.3968 | -0.0132 | 0.4846 | 0.3008 |
| majority_class | 0.4872 | nan | 0.5 | 0.2184 |

## Confusion matrix (combined scorer, test split)

| actual | No Fit | Potential Fit | Good Fit |
|---|---|---|---|
| No Fit | 388 | 205 | 264 |
| Potential Fit | 124 | 137 | 183 |
| Good Fit | 168 | 141 | 149 |

## Synthetic pairs with known answers

| pair_accuracy | requirement_accuracy | covered_detection_accuracy | pairs | requirements |
|---|---|---|---|---|
| 0.8667 | 0.8667 | 0.9 | 15 | 90 |

## NLI hypothesis forms

| scorer | accuracy | spearman | roc_auc | macro_f1 | hypothesis_form | premise_window |
|---|---|---|---|---|---|---|
| nli_coverage | 0.3644 | -0.0036 | 0.4948 | 0.3264 | raw | 0 |
| combined | 0.3985 | 0.1001 | 0.5505 | 0.3672 | raw | 0 |
| nli_coverage | 0.3553 | -0.0243 | 0.4818 | 0.3167 | template | 0 |
| combined | 0.3764 | 0.0866 | 0.5427 | 0.3519 | template | 0 |
| nli_coverage | 0.3655 | 0.0014 | 0.4929 | 0.3283 | raw | 1 |
| combined | 0.3832 | 0.0844 | 0.5393 | 0.3611 | raw | 1 |

## Secondary benchmark (NDCG@10, partly circular)

| scorer | ndcg@10 | jobs |
|---|---|---|
| keyword_overlap | 0.963 | 20 |
| sbert_document | 0.9682 | 20 |
| sbert_requirements | 0.9636 | 20 |
| cross_requirements | 0.9633 | 20 |
| nli_coverage | 0.9576 | 20 |
| combined | 0.958 | 20 |

## Skill extraction vs job.csv clean_skills (silver)

| precision | recall | f1 | jobs |
|---|---|---|---|
| 0.1234 | 0.2214 | 0.1585 | 1167 |

## Hand-labeled requirement pairs

| method | accuracy | precision | recall | f1 | false_support_vocab_only | pairs |
|---|---|---|---|---|---|---|
| cross_encoder | 0.573 | 0.5 | 0.8553 | 0.6311 | 0.7833 | 178 |
| nli_raw | 0.764 | 0.7179 | 0.7368 | 0.7273 | 0.1667 | 178 |
| nli_template | 0.6966 | 0.6447 | 0.6447 | 0.6447 | 0.2667 | 178 |
