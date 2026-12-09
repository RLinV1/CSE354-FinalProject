# Resume ATS Analyzer

CSE354 NLP project. Give it a resume and a job description: it shows which requirements the resume proves, nearly proves or misses, and labels the pair No Fit, Potential Fit or Good Fit. A course project, not a hiring tool.

## Course requirements

### 1. Original source

No starter code: everything in `src/`, `web/` and `tests/` was written for this project, so every file in section 2 is ours. It builds on these libraries, models and datasets:

- Pretrained models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5), [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), [DeBERTa-v3-base NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-base), [DeBERTa-v3-large NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli), [JobBERT skills](https://huggingface.co/jjzha/jobbert_skill_extraction), [ESCOXLM-R skills](https://huggingface.co/jjzha/escoxlmr_skill_extraction), [spaCy en_core_web_sm](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
- Data: [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (labeled pairs, training and test), [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching) (skill list)

### 2. Files and functions

We wrote every file. The main code is the `ats` command-line tool, listed here with its main functions. More detail per file: [docs/STRUCTURE.md](docs/STRUCTURE.md).

| What | File | Main functions |
|---|---|---|
| `ats` command | `src/ats_analyzer/cli.py` | `run_analyze`, `run_evaluate`, `run_experiment`, `run_errors`, `run_serve` |
| Step 1: requirements, resume lines, skills | `src/ats_analyzer/extract.py` | `segment_job`, `segment_resume`, `extract_entities`, `keyword_overlap` |
| Steps 2 and 3: find and re-rank resume lines | `src/ats_analyzer/match.py` | `load_models`, `retrieve`, `rerank` |
| Steps 4 and 5, one pair end to end | `src/ats_analyzer/report.py` | `requirement_status`, `pipeline_features`, `final_probabilities`, `build_report`, `trained_fit`, `analyze` |
| Trained classifier | `src/ats_analyzer/train.py` | `resume_disjoint_split`, `train_classifier`, `predict_probs`, `classifier_metrics` |
| Pipeline scoring and tuning | `src/ats_analyzer/evaluate.py` | `compute_raws`, `primary_metrics`, `fit_final_step`, `tuning_grid`, `tune_config`, `run` |
| Experiments | `src/ats_analyzer/experiments.py` | `fair_pairs`, `run_pipeline`, `run_finetune`, `run_skill_extractors`, `run` |
| Error analysis | `src/ats_analyzer/errors.py` | `error_rows`, `error_groups`, `run` |
| Datasets and skill list | `src/ats_analyzer/data.py` | `load_fit_pairs`, `build_skill_dictionary` |
| PDF and text upload | `src/ats_analyzer/documents.py` | `read_document` |
| Tests | `tests/` | |

Optional web front end (not required; a demo of the same pipeline and classifier): `src/ats_analyzer/api.py` (web server) and `web/` (React app, tests in `web/src/**/*.test.tsx` and `web/e2e/`).

### 3. Commands to train and test

Install first (see [Install](#1-install)). Each command uses the fair split (training pairs to learn, the 426 test pairs to test) and saves its results under `results/`, where the app reads them.

**Baselines**

| Command | Trains and tests | Time |
|---|---|---|
| `uv run ats experiment resume_lookup --no-overlap` | Guess from the resume alone | under 1 min |
| `uv run ats experiment tfidf_resume --no-overlap` | Word-count model, resume only | about 1 min |
| `uv run ats experiment tfidf_both --no-overlap` | Word-count model, resume and job | about 1 min |
| `uv run ats evaluate --no-overlap` | Tests keyword match, random guessing and always-most-common, plus the pipeline (below) | about 2 min once cached |

**Our systems**

| Command | Trains or tests | Time |
|---|---|---|
| `uv run ats evaluate --tune --no-overlap` | Pipeline (the app): learns the step-4 cut-offs and step-5 weights from training pairs, then tests. Writes `results/primary.csv` (test), `results/primary_train.csv` (training pairs) and `results/tuning_grid.csv` (every cut-off pair tried) | about 2 min once cached |
| `uv run ats experiment pipeline_minilm --no-overlap` | Pipeline (the app), saved as an experiment record | a few min |
| `uv run ats experiment pipeline_large --no-overlap` | Experiment 2's pipeline (BGE-large, BGE-reranker) | about 50 min on GPU the first time, about 1 min once its model outputs are cached |
| `uv run ats train --no-overlap` | Trains the app's classifier (BGE-reranker-v2-m3, LoRA) | about 28 min on an RTX 3060 laptop |
| `uv run ats experiment finetune_bge_reranker --no-overlap --skip-training` | Tests the saved app classifier | minutes |
| `uv run ats experiment finetune_deberta_large --no-overlap` | Trains and tests Experiment 2's DeBERTa-v3-large classifier (LoRA) | about 46 min on GPU |
| `uv run ats experiment finetune_jobbert --no-overlap` | Trains and tests the JobBERT classifier | about 12 min on GPU |
| `uv run ats experiment finetune_minilm --no-overlap` | Trains and tests the MiniLM classifier | about 2 min on GPU |
| `uv run ats experiment finetune_deberta --no-overlap` | Trains and tests Experiment 1's classifier (DeBERTa-v3-base) | about 20 min on GPU |
| `uv run ats experiment skill_extractors` | Step 1 skill finding: tests our skill list against the JobBERT and ESCOXLM-R skill models on 300 job ads. Saves `results/experiments/skill_extractors.json` | a few min on GPU |
| `uv run ats errors --no-overlap` | Error analysis of the app pipeline: `results/errors.csv` (one row per test pair) and `results/error_groups.csv` (error rate by label, length and overlap). Full record with example pairs and edit tests: [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md) | under 1 min once cached |

### 4. Trained models and data

| Model | Base model | Trained on | Size |
|---|---|---|---|
| BGE-reranker-v2-m3, LoRA (the app's classifier) | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 2,574 fair-split training pairs from [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | 2.2 GB |
| DeBERTa-v3-large, LoRA (Experiment 2) | [MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | the same pairs | 1.7 GB |
| JobBERT (Experiment 2) | [jjzha/jobbert-base-cased](https://huggingface.co/jjzha/jobbert-base-cased) | the same pairs | 414 MB |
| MiniLM re-ranker (Experiment 2) | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | the same pairs | 88 MB |
| DeBERTa-v3-base (Experiment 1) | [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base) | the same pairs | 712 MB |

The trained weights are too large for git: they are kept in `models/`, which git ignores. `uv run ats train --no-overlap` rebuilds the app's classifier from its base model.

Layers: MiniLM 6, DeBERTa-v3-base and JobBERT 12, DeBERTa-v3-large, BGE-large and BGE-reranker-v2-m3 24. All models are pretrained transformers; none is trained from scratch.

### 5. Prompts

None. No model in this project takes a written prompt, so there is no prompt file.

### 6. Software requirements

- Python 3.12.15, managed with [uv](https://docs.astral.sh/uv/)
- PyTorch 2.14.1 with CUDA 12.6 (CPU also works, only slower)
- transformers 5.25.0, sentence-transformers 6.3.0, PEFT 0.22.0
- spaCy 3.8.18 with en_core_web_sm 3.8.0
- scikit-learn 1.9.1, pandas 3.1.2
- FastAPI 0.165.0
- Web app: Node 22.12, React 19.3, Vite 8.4, Recharts 3.11

Exact versions of everything: `uv.lock` and `web/package-lock.json`.

## How the app works

Two answers, side by side:

1. **Pipeline.** Splits the job into requirements and looks for a resume line that proves each one. Models are used as downloaded; only two cut-offs and the step-5 weights are learned. It can point at its evidence.
2. **Trained model (the classifier).** One model trained on our labeled pairs. Reads job and resume together and picks a label. It cannot point at evidence.

```mermaid
flowchart TB
    JD[/"Job description"/] --> REQ["1 · Split the job into requirements and find skill words"]
    RS[/"Resume"/] --> LIN["1 · Split the resume into lines and find skill words"]
    REQ --> RET["2 · Find the 5 resume lines closest in meaning to each requirement"]
    LIN --> RET
    RET --> RR["3 · Re-rank those lines, most relevant first"]
    RR --> CUT{"4 · How relevant is the best line?"}
    CUT -->|above the high cut-off| COV(["strong match"])
    CUT -->|above the low cut-off, or same skill| PAR(["partial"])
    CUT -->|neither| MIS(["missing"])
    COV & PAR & MIS --> SC["5 · Learned weights combine the step scores and resume and job length → score out of 100 and label"]
    JD & RS --> CLF["Trained model: reads both together"]
    SC & CLF --> OUT[["Analyze page: score, label, a card per requirement, missing skills, trained model's label"]]
```

*Step 5 used to be a fixed formula: 70% requirements met + 30% skill words shared. We picked 70/30 by hand at the start and never tuned it. It is now replaced by weights learned from the training pairs.*

*Step 4 used to run an NLI model (MiniLM, then DeBERTa-v3-base or -large) that read each requirement with its best resume line and decided whether the line proves it. It scored no better than a cut-off on the re-ranker's score, so we dropped it and use one model fewer.*

**Pages.**
- **Analyze:** paste, upload or pick a sample (15 resumes and 5 jobs we wrote, not used for testing). Shows the score, a card per requirement, missing skills and the trained model's label.
- **Results:** how the pipeline and each step score on the test pairs, the confusion matrices of the pipeline and the trained classifier, and the cut-off grid.
- **Experiments:** every model we tried on the fair split, the old-split record, the wrong-job test and training curves.

What each file does: [docs/STRUCTURE.md](docs/STRUCTURE.md).

## Models

Size is the number of parameters (M = million).

| Step | What it does | Current model (size) | Also tested |
|---|---|---|---|
| 1. Find skills | Spots skill words | spaCy + our skill list | JobBERT and ESCOXLM-R skill finders |
| 2. Find candidate lines | Finds resume lines close in meaning to each requirement | MiniLM (22M) | BGE-large (335M), Qwen3-Embedding (0.6B) |
| 3. Re-rank | Puts the most relevant line first | MiniLM (22M) | BGE-reranker-v2-m3 (568M), Qwen3 re-ranker (0.6B) |
| 4. Decide | Strong match, partial or missing, from the re-ranker's score and two cut-offs | no extra model | NLI models: MiniLM (82M), DeBERTa-v3-base (184M), DeBERTa-v3-large (435M) |
| Trained model | Reads job and resume together and picks a label | BGE-reranker-v2-m3 with LoRA, trained on the fair split (568M) | DeBERTa-v3-large (435M), DeBERTa-v3-base (184M), JobBERT (110M), MiniLM (22M) |

Full IDs: `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `BAAI/bge-large-en-v1.5`, `BAAI/bge-reranker-v2-m3` (also the trained model), `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `jjzha/jobbert-base-cased`, `jjzha/jobbert_skill_extraction`, `jjzha/escoxlmr_skill_extraction`.

A model replaces the current one only if its Score is more than 0.03 higher. Choices use training and validation pairs; test pairs only report final numbers.

## Data

| Part | Pairs | Used for |
|---|---|---|
| Training | 2,574 | Training classifiers; a 755-pair sample tunes the pipeline |
| Validation | 319 | Picking the best training pass |
| Test | 426 | Final scores only |

Pairs (one resume, one job, one label) come from [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit). A quarter of all resumes are set aside: test keeps only pairs with those resumes and training drops them, so **no resume is in both training and test**, and test jobs never appear in training. Validation uses another 20% of resumes and a quarter of the training jobs, so it is unseen too. [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching) supplies the skill list (3,664 skills from its resumes, minus 47 words that are never a skill alone, like "support" or "analyst").

| Number | Meaning | Guessing | Perfect |
|---|---|---|---|
| **Score** (macro-F1) | Share of right labels, each label counted equally. The main number. | ~0.33 | 1.0 |
| **Good beats bad** (ROC-AUC) | How often a Good Fit pair scores above a No Fit pair | 0.5 | 1.0 |
| **Drop with wrong job** | Score with the right job ad minus Score with a random wrong job ad (each resume keeps its real label). Big = the model uses the job ad; near 0 = it ignores the job ad | - | large |

With 426 test pairs, differences under about 0.05 are noise.

## Experiments

### Experiment 1 vs 2 vs 3

| Step | Experiment 1 (size) | Experiment 2 (size) | Experiment 3 (size) |
|---|---|---|---|
| Goal | get it working with small models | strongest models for a 6 GB GPU | best models for an 8 GB GPU, read whole resumes |
| 2. Find candidate lines | MiniLM (22M) | BGE-large (335M) | BGE-large (335M), with its query prefix |
| 3. Re-rank | MiniLM (22M) | BGE-reranker-v2-m3 (568M) | Qwen3 re-ranker (0.6B) |
| 4. Decide | re-ranker cut-off (was MiniLM NLI, 82M) | re-ranker cut-off (was DeBERTa-v3-large NLI, 435M) | DeBERTa-v3-large NLI (435M) |
| Trained model | DeBERTa-v3-base, every weight (184M) | DeBERTa-v3-large, LoRA (435M); then MiniLM, JobBERT and BGE-reranker-v2-m3 (LoRA, 568M, the app) | ModernBERT-large NLI, LoRA (395M), 2,048 tokens |
| Run on | fair split and old split | fair split and old split | old split only |

### Results

Experiments 1, 2 and 3. Pipeline models are listed for steps 2 and 3. Precision and recall are averaged over the three labels; a dash means not measured.

**Fair split** (426 test pairs, no resume in both training and test), except the two Experiment 3 rows marked \*:

| Type | Model | Score | Good beats bad | Precision | Recall | Drop with wrong job |
|---|---|---|---|---|---|---|
| Trained classifier | Exp 2: BGE-reranker-v2-m3 (LoRA) (the app) | **0.445** | 0.638 | 0.515 | **0.467** | **0.153** |
| Pipeline | Exp 1: MiniLM, MiniLM, with resume and job length in step 5 (the app) | 0.405 | 0.676 | 0.406 | 0.404 | 0.105 |
| Pipeline | Exp 2: BGE-large, BGE-reranker, with resume and job length in step 5 | 0.405 | 0.651 | 0.405 | 0.407 | 0.073 |
| Pipeline | Same, plus extra step counts (separate run) | 0.398 | **0.702** | 0.400 | 0.397 | 0.087 |
| Pipeline | Exp 1 without resume and job length in step 5 | 0.392 | 0.654 | 0.393 | 0.392 | 0.088 |
| Pipeline | Exp 2 without resume and job length in step 5 | 0.407 | 0.644 | 0.406 | 0.408 | 0.081 |
| Pipeline | Exp 1 with the old fixed 70/30 step 5 | 0.387 | 0.605 | 0.397 | 0.399 | 0.067 |
| Pipeline | Exp 2 with the old fixed 70/30 step 5 | 0.386 | 0.606 | 0.398 | 0.396 | 0.055 |
| Trained classifier | Exp 2: JobBERT | 0.405 | 0.627 | 0.405 | 0.408 | 0.058 |
| Trained classifier | Exp 2: DeBERTa-v3-large (LoRA) | 0.367 | 0.576 | 0.374 | 0.370 | 0.034 |
| Trained classifier | Exp 2: MiniLM re-ranker | 0.352 | 0.476 | 0.352 | 0.353 | 0.066 |
| Trained classifier | Exp 1: DeBERTa-v3-base | 0.351 | 0.497 | 0.369 | 0.365 | 0.038 |
| Pipeline | Exp 3: BGE-large with query prefix, Qwen3 re-ranker, DeBERTa-v3-large NLI (old split\*) | 0.361 | 0.539 | - | - | - |
| Trained classifier | Exp 3: ModernBERT-large NLI (LoRA), 2,048 tokens (old split\*) | 0.456 | 0.664 | - | - | 0.103 |
| Keyword match | Share of the job's skills found in the resume | 0.376 | 0.627 | 0.385 | 0.390 | 0.059 |
| Comparison | Word-count model, resume and job | 0.431 | 0.639 | **0.531** | 0.443 | 0.098 |
| Comparison | Word-count model, resume only | 0.393 | 0.596 | 0.449 | 0.405 | 0.000 |
| Comparison | Guess from the resume alone | 0.212 | 0.500 | 0.155 | 0.333 | 0.000 |
| Comparison | Random guessing | 0.295 | 0.465 | 0.298 | 0.297 | 0.000 |

\* **Limitation: Experiment 3 was only run on the old split** (1,759 test pairs; 99.9% of test resumes were also in training, so models could memorise them). Its numbers are not comparable with the fair-split rows and are likely too high for the trained classifier. It was not re-run on the fair split because its NLI step was removed from the code and the ModernBERT weights were not kept. Precision, recall and the pipeline's wrong-job drop were not saved for it.

A word-count model learns which words (like "Python" or "nurse") go with each label. The Experiments tab of the app shows the same table.

![Score by experiment](docs/figures/scores_by_experiment.png)

![Score with the right job ad vs a random wrong job ad](docs/figures/wrong_job.png)

![Confusion matrices of the app's pipeline and trained classifier](docs/figures/confusion.png)

The same confusion matrices are on the Results page of the app.

### Training vs test, and the cut-off search

The pipeline's step-4 cut-offs and step-5 weights are learned from 755 training pairs. **Pipeline on training vs test pairs** (`results/primary_train.csv`, `results/primary.csv`):

| Pipeline part | Score, training | Score, test | Good beats bad, training | Good beats bad, test |
|---|---|---|---|---|
| Matching skill words | 0.388 | 0.376 | 0.651 | 0.627 |
| Whole resume vs whole job (meaning) | 0.421 | 0.357 | 0.646 | 0.608 |
| Step 2 alone: each requirement vs its closest line | 0.389 | 0.326 | 0.614 | 0.522 |
| Step 3 alone: re-ranking the closest lines | 0.417 | 0.373 | 0.639 | 0.620 |
| Share of requirements with a strong match | 0.339 | 0.319 | 0.569 | 0.529 |
| All steps combined (the app's pipeline) | 0.460 | 0.405 | 0.682 | 0.676 |
| Random guessing | 0.338 | 0.295 | 0.473 | 0.465 |
| Always most common | 0.220 | 0.212 | 0.500 | 0.500 |

Every part scores a little higher on the pairs it learned from; the gap for the full pipeline is 0.05.

**Step-4 cut-off search** (`results/tuning_grid.csv`). Each cell is Score on training pairs / Score on test pairs. The app uses the setting with the best training Score (bold: high 0.5, low 0.3); test pairs were not used to choose it.

| High cut-off \ low cut-off | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| 0.5 | 0.443 / 0.402 | 0.447 / 0.403 | 0.453 / 0.406 | **0.460 / 0.405** | - |
| 0.6 | 0.447 / 0.401 | 0.447 / 0.406 | 0.447 / 0.404 | 0.449 / 0.403 | 0.452 / 0.406 |
| 0.7 | 0.441 / 0.393 | 0.445 / 0.402 | 0.441 / 0.398 | 0.443 / 0.393 | 0.445 / 0.404 |
| 0.8 | 0.447 / 0.403 | 0.452 / 0.405 | 0.453 / 0.400 | 0.452 / 0.400 | 0.454 / 0.400 |
| 0.9 | 0.456 / 0.405 | 0.452 / 0.406 | 0.456 / 0.399 | 0.456 / 0.404 | 0.458 / 0.408 |

Every setting lands between 0.39 and 0.41 on test pairs, so the cut-offs matter much less than the models and the step-5 weights.

![Pipeline test Score for each cut-off pair](docs/figures/cutoff_grid.png)

**Step 1: finding skills** (300 job ads from nonameee12233/job-resume-matching, scored against each ad's listed skills):

| Method | Precision | Recall | F1 | Phrases per ad |
|---|---|---|---|---|
| Our skill list (spaCy), the app | **0.186** | **0.238** | **0.209** | 29.5 |
| JobBERT skill model | 0.106 | 0.213 | 0.142 | 33.0 |
| ESCOXLM-R skill model | 0.089 | 0.195 | 0.123 | 36.0 |

### What we learned

- **The old split let models memorise resumes.** On the fair split, guessing from the resume alone fell from 0.420 to 0.212, and the trained classifiers fell from 0.43–0.44 to 0.35–0.37. DeBERTa-v3-base now ranks no better than a coin flip (0.497).
- **Validation pairs also leaked jobs.** Validation jobs were in training, so validation Scores looked fine while test Scores fell. Validation now uses unseen resumes and unseen jobs.
- **The pipeline barely moved (0.35–0.41 on both splits),** since its models are not trained on our pairs.
- **The trained BGE-reranker classifier scores best on the fair split** (0.445, recall 0.467), so the app uses it. The same model used as step 3 of the pipeline gets 0.405, so the gain comes from training it on our pairs. Its Score falls the most with a wrong job ad (0.445 to 0.293, near guessing), so it reads the job. Its lead over the pipeline (0.04) is under the noise level, the pipeline still ranks Good above No Fit better (0.676 vs 0.638), and only the pipeline shows which requirements are missing, so the app shows both.
- **Our skill list beats both skill-finding models.** On 300 job ads from [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching), it scores 0.209 F1 against JobBERT 0.142 and ESCOXLM-R 0.123. Those job ads are all in capitals, which JobBERT cannot read, so the models get lowercased text. The list wins because it was collected from the same dataset's resumes, so it names skills the way the answers do, while the models tag phrases like "building data pipelines". Its limit: it only finds skills it already knows, and about half the listed skills are not in it. Skipping 47 words that are never a skill alone raised our list from 0.179; on 300 other ads, where the words were not picked, it went from 0.166 to 0.193.
- **Bigger models did not help the pipeline.** With the same steps 4 and 5, Experiment 2 (BGE-large, 335M and 568M) ties Experiment 1 (MiniLM, 22M) at 0.405 and ranks slightly worse (0.651 vs 0.676), so the app keeps the small models. Replacing the NLI step with a re-ranker cut-off scored the same and needs one model fewer.
- **Training the large model took three fixes:** load it in full precision (half precision turned weights into "not a number"), skip updates that would break the weights, and put its labels in our order (raised the first-pass validation Score from 0.242 to 0.370).

### How the trained model is trained

Job and resume are joined and cut to 512 tokens (about 400 words). The model picks one of the 3 labels; rarer labels count more in the loss. The pass with the best validation Score is tested once on the test and wrong-job pairs.

| Setting | BGE-reranker-v2-m3 (the app) | DeBERTa-v3-large (Exp 2) | JobBERT (Exp 2) | MiniLM (Exp 2) | DeBERTa-v3-base (Exp 1) |
|---|---|---|---|---|---|
| Trained weights | LoRA add-on layers (rank 16, alpha 32, every linear layer; 8.1M of 576M); the rest stays fixed | LoRA, same settings | every weight (108M) | every weight (23M) | every weight |
| Optimizer | AdamW, weight decay 0.01 | same | same | same | same |
| Learning rate | 1e-4, 10% warm-up then linear decay | 1e-4, same schedule | 2e-5, same schedule | 3e-5, same schedule | 2e-5, same schedule |
| Batch | 4 pairs, updates every 4 batches (16 pairs) | same | same | 16 pairs, updates every batch | 4 pairs, updates every 4 batches |
| Passes (epochs) | 3 | 3 | 3 | 3 | 3 |
| Other | full precision, gradients clipped at 1.0 | same | same | same | same |
| Training time (RTX 3060 laptop, 6 GB) | 28 min | 46 min | about 8 min | 78 s | 16 min |

**Validation Score after each pass** (319 validation pairs, unseen resumes and jobs):

| Model | Pass 1 | Pass 2 | Pass 3 | Test |
|---|---|---|---|---|
| BGE-reranker-v2-m3 (the app) | 0.345 | **0.400** | 0.389 | 0.445 |
| JobBERT | 0.316 | **0.402** | 0.390 | 0.405 |
| DeBERTa-v3-large | 0.239 | 0.414 | **0.422** | 0.367 |
| MiniLM | 0.403 | 0.421 | **0.422** | 0.352 |
| DeBERTa-v3-base (Experiment 1) | 0.298 | 0.291 | **0.305** | 0.351 |

Bold = the pass kept and tested.

![Validation Score per pass for each trained classifier](docs/figures/training_curves.png)

## Run it

### 1. Install

Needs [uv](https://docs.astral.sh/uv/) and Node 22. Keep the virtual environment outside OneDrive:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\venvs\cse354"
```

```powershell
uv sync
```

```powershell
cd web; npm install; npm run build; cd ..
```

The pipeline models (MiniLM) download from Hugging Face on first use. The trained classifier is loaded from `models\fit-bge-reranker-no-overlap` in the repository, which git ignores (set `ATS_MODEL_DIR` to use another folder); build it with `uv run ats train --no-overlap` (see [Trained models and data](#4-trained-models-and-data)). Without it, the app runs the pipeline only.

### 2. Run a sample from the command line

```powershell
uv run ats analyze samples/resume.txt samples/job.txt
```

Takes about a minute, most of it loading models. Both answers print:

```
Score: 80.6 / 100 (Good Fit)
Requirements: 2 covered, 3 partial, 1 missing
Trained classifier: Potential Fit (59%, BAAI/bge-reranker-v2-m3)
Missing qualifications:
  - Experience with AWS and Terraform
  - aws
  - terraform
```

Any `.txt` or `.pdf` resume and job work. `samples/synthetic/` has 15 more resumes and 5 jobs; `samples/synthetic/labels.csv` gives the label each should get.

### 3. Run the app

```powershell
uv run ats serve
```

Open http://127.0.0.1:8000. On **Analyze**, pick a sample (or paste or upload your own) and press Analyze. The pipeline's score and requirement cards show next to the trained classifier's label. **Results** and **Experiments** show the tables in this README.

The first analysis takes about 40 seconds while the models load; later ones take a few seconds. Stop the server with Ctrl+C.

To change the web app and see edits live, run the server above in one terminal and the Vite dev server in another, then open http://localhost:5173 (it sends `/api` calls to the server on port 8000):

```powershell
cd web; npm run dev
```

### 4. Test it

| Command | What it checks |
|---|---|
| `uv run pytest -m "not models and not data"` | Python tests that need no downloads (about 1.5 min) |
| `uv run pytest` | All Python tests, including ones that load the real models and datasets |
| `uv run ruff check` | Python lint |
| `npm run lint; npm run typecheck; npm test` (in `web/`) | Frontend lint, types and component tests |
| `npm run e2e -- --project mocked` (in `web/`) | Browser tests against a fake backend |
| `$env:LIVE = 1; npm run e2e -- --project live` (in `web/`, with `ats serve` running) | Browser tests against the real app: analyzes the sample and uploads a file |

## Limitations

- Requirement splitting and skill matching follow fixed rules and miss some formats.
- PDFs with several columns can come out scrambled; the Analyze page lets you fix the text.
- The labels are noisy, and the fair test set is small (426 pairs).
- Experiment 3 was only tested on the old split, where test resumes were also in training, so its results cannot be compared with Experiments 1 and 2.
- Not checked for unfairness to any group.
