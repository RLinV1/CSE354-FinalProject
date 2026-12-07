# Resume ATS Analyzer

CSE354 NLP project. Give it a resume and a job description: it shows which requirements the resume proves, nearly proves or misses, and labels the pair No Fit, Potential Fit or Good Fit. A course project, not a hiring tool.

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

*Step 4 used to run an NLI model (MiniLM, then DeBERTa-v3-base or -large) that read each requirement with its best resume line and decided whether the line proves it. On the fair split it scored the same as a cut-off on the re-ranker's score (0.358 vs 0.366 for Experiment 1), so we dropped it and use one model fewer.*

**Pages.**
- **Analyze:** paste, upload or pick a sample (15 resumes and 5 jobs we wrote, not used for testing). Shows the score, a card per requirement, missing skills and the trained model's label.
- **Results:** how the pipeline and each step score on the test pairs.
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
| Trained model | Reads job and resume together and picks a label | DeBERTa-v3-large, trained on the fair split (435M) | MiniLM (22M), JobBERT (110M), BGE-reranker (568M) |

Full IDs: `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `BAAI/bge-large-en-v1.5`, `BAAI/bge-reranker-v2-m3`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (trained model), `jjzha/jobbert_skill_extraction`, `jjzha/escoxlmr_skill_extraction`.

A model replaces the current one only if its Score is more than 0.03 higher. Choices use training and practice pairs; test pairs only report final numbers.

## Data

| Part | Pairs | Used for |
|---|---|---|
| Training | 2,574 | Training classifiers; a 755-pair sample tunes the pipeline |
| Practice | 319 | Picking the best training pass |
| Test | 426 | Final scores only |

Pairs (one resume, one job, one label) come from [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit). A quarter of all resumes are set aside: test keeps only pairs with those resumes and training drops them, so **no resume is in both training and test**, and test jobs never appear in training. Practice uses another 20% of resumes and a quarter of the training jobs, so it is unseen too. [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching) supplies the skill list (3,664 skills from its resumes, minus 47 words that are never a skill alone, like "support" or "analyst").

| Number | Meaning | Guessing | Perfect |
|---|---|---|---|
| **Score** (macro-F1) | Share of right labels, each label counted equally. The main number. | ~0.33 | 1.0 |
| **Good beats bad** (ROC-AUC) | How often a Good Fit pair scores above a No Fit pair | 0.5 | 1.0 |

With 426 test pairs, differences under about 0.05 are noise.

## Experiments

### Experiment 1 vs 2 vs 3

| Step | Experiment 1 (size) | Experiment 2 (size) | Experiment 3 (size) |
|---|---|---|---|
| Goal | get it working with small models | strongest models for a 6 GB GPU | best models for an 8 GB GPU, read whole resumes |
| 2. Find candidate lines | MiniLM (22M) | BGE-large (335M) | BGE-large (335M), with its query prefix |
| 3. Re-rank | MiniLM (22M) | BGE-reranker-v2-m3 (568M) | Qwen3 re-ranker (0.6B) |
| 4. Decide | re-ranker cut-off (was MiniLM NLI, 82M) | re-ranker cut-off (was DeBERTa-v3-large NLI, 435M) | DeBERTa-v3-large NLI (435M) |
| Trained model | DeBERTa-v3-base, every weight (184M) | DeBERTa-v3-large, LoRA (435M) | ModernBERT-large NLI, LoRA (395M), 2,048 tokens |
| Run on | fair split and old split | fair split and old split | old split only |

### Results: fair split vs old split

Experiments 1 and 2 on both splits. Pipeline models are listed for steps 2 and 3. Precision and recall are averaged over the three labels; a dash means not measured.

**Fair split** (426 test pairs, no resume in both training and test):

| Type | Model | Score | Good beats bad | Precision | Recall |
|---|---|---|---|---|---|
| Pipeline | Exp 1: MiniLM, MiniLM, with resume and job length in step 5 (the app) | **0.405** | 0.676 | 0.406 | 0.404 |
| Pipeline | Same, plus extra step counts (separate run) | 0.398 | **0.702** | 0.400 | 0.397 |
| Pipeline | Exp 1 without length in step 5 (earlier run) | 0.366 | 0.628 | - | - |
| Pipeline | Exp 2: BGE-large, BGE-reranker, without length (earlier run) | 0.345 | 0.642 | - | - |
| Pipeline | Exp 1, NLI decides, fixed 70/30 (earlier version) | 0.358 | 0.594 | - | - |
| Pipeline | Exp 2, NLI decides, fixed 70/30 (earlier version) | 0.364 | 0.600 | - | - |
| Trained classifier | Exp 1: DeBERTa-v3-base | 0.351 | 0.497 | 0.369 | 0.365 |
| Trained classifier | Exp 2: DeBERTa-v3-large (LoRA) | 0.367 | 0.576 | - | - |
| Keyword match | Share of the job's skills found in the resume | 0.376 | 0.627 | - | - |
| Comparison | Word-count model, resume and job | **0.431** | 0.639 | **0.531** | **0.443** |
| Comparison | Word-count model, resume only | 0.393 | 0.596 | 0.449 | 0.405 |
| Comparison | Guess from the resume alone | 0.212 | 0.500 | 0.155 | 0.333 |
| Comparison | Random guessing | 0.295 | 0.465 | - | - |

**Old split** (1,759 test pairs; 99.9% of test resumes were also in training, so models could memorise them). Kept as a record:

| Type | Model | Score | Good beats bad |
|---|---|---|---|
| Pipeline | Exp 1: MiniLM, MiniLM, MiniLM NLI | 0.387 | 0.592 |
| Pipeline | Exp 1, learned step weights | 0.400 | 0.608 |
| Pipeline | Exp 2: BGE-large, BGE-reranker, DeBERTa-v3-large NLI | 0.355 | 0.556 |
| Trained classifier | Exp 1: DeBERTa-v3-base | 0.430 | 0.665 |
| Trained classifier | Exp 2: DeBERTa-v3-large (LoRA) | 0.438 | 0.702 |
| Keyword match | Share of the job's skills found in the resume | 0.361 | 0.579 |
| Comparison | Word-count model, resume only | 0.441 | 0.670 |
| Comparison | Word-count model, resume and job | 0.436 | 0.647 |
| Comparison | Random guessing | 0.301 | 0.485 |

A word-count model learns which words (like "Python" or "nurse") go with each label. The Experiments tab of the app shows the same two tables.

### What we learned

- **The old split let models memorise resumes.** On the fair split, guessing from the resume alone fell from 0.420 to 0.212, and the trained classifiers fell from 0.43–0.44 to 0.35–0.37. DeBERTa-v3-base now ranks no better than a coin flip (0.497).
- **Practice pairs also leaked jobs.** Practice jobs were in training, so practice Scores looked fine while test Scores fell. Practice now uses unseen resumes and unseen jobs.
- **The pipeline barely moved (0.35–0.41 on both splits),** since its models are not trained on our pairs.
- **Nothing clearly wins on the fair split.** The word-count model reading both texts scores best (0.431) and the pipeline with length ranks best (0.702), but most rows are within noise of each other.
- **Our skill list beats both skill-finding models.** On 300 job ads from [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching), it scores 0.209 F1 against JobBERT 0.142 and ESCOXLM-R 0.123. Those job ads are all in capitals, which JobBERT cannot read, so the models get lowercased text. The list wins because it was collected from the same dataset's resumes, so it names skills the way the answers do, while the models tag phrases like "building data pipelines". Its limit: it only finds skills it already knows, and about half the listed skills are not in it. Skipping 47 words that are never a skill alone raised our list from 0.179; on 300 other ads, where the words were not picked, it went from 0.166 to 0.193.
- **Bigger models did not help the pipeline.** Experiment 2 scores below Experiment 1. Replacing the NLI step with a re-ranker cut-off scored the same and needs one model fewer.
- **Training the large model took three fixes:** load it in full precision (half precision turned weights into "not a number"), skip updates that would break the weights, and put its labels in our order (raised the first-pass practice Score from 0.242 to 0.370).

### How the trained model is trained

Job and resume are joined and cut to 512 tokens (about 400 words). LoRA trains small add-on layers instead of the whole model, so it fits a 6 GB GPU. 3 passes, updates every 16 pairs, rarer labels weighted more. The pass with the best practice Score is tested once on the test and wrong-job pairs. Progress saves every 40 updates.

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

The pipeline models (MiniLM) download from Hugging Face on first use. The trained classifier is loaded from `%LOCALAPPDATA%\cse354\fit-classifier-large-no-overlap` (set `ATS_MODEL_DIR` to use another folder); build it with `uv run ats train` (see [Trained models](#trained-models)). Without it, the app runs the pipeline only.

### 2. Run a sample from the command line

```powershell
uv run ats analyze samples/resume.txt samples/job.txt
```

Takes about 40 seconds, most of it loading models. Both answers print:

```
Score: 80.6 / 100 (Good Fit)
Requirements: 2 covered, 3 partial, 1 missing
Trained classifier: Potential Fit (75%, MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)
Missing qualifications:
  - Experience with AWS and Terraform
```

Any `.txt` or `.pdf` resume and job work. `samples/synthetic/` has 15 more resumes and 5 jobs; `samples/synthetic/labels.csv` gives the label each should get.

### 3. Run the app

```powershell
uv run ats serve
```

Open http://127.0.0.1:8000. On **Analyze**, pick a sample (or paste or upload your own) and press Analyze. The pipeline's score and requirement cards show next to the trained classifier's label. **Results** and **Experiments** show the tables in this README.

### 4. Reproduce the numbers

| Command | What it does | Time |
|---|---|---|
| `uv run ats experiment tfidf_both --no-overlap` | Word-count model, resume and job (a baseline) | about 1 min |
| `uv run ats experiment resume_lookup --no-overlap` | Guess from the resume alone (a baseline) | under 1 min |
| `uv run ats evaluate --no-overlap` | Score the pipeline, keyword match and random guessing on the fair test pairs | about 2 min once cached, longer the first time |
| `uv run ats evaluate --tune --no-overlap` | Same, and re-learn the step-4 cut-offs and step-5 weights from training pairs | |
| `uv run ats experiment pipeline_minilm --no-overlap` | The app's pipeline as an experiment record | |
| `uv run ats experiment pipeline_large --no-overlap` | Experiment 2's pipeline (BGE-large, BGE-reranker) | about 50 min on GPU |
| `uv run ats train` | Train the app's classifier (DeBERTa-v3-large, LoRA) | about 2.5 hours on an RTX 3060 laptop |
| `uv run ats experiment finetune_deberta --no-overlap` | Train and test Experiment 1's classifier (DeBERTa-v3-base) | hours |
| `uv run ats experiment finetune_deberta_large --no-overlap --skip-training` | Test a saved classifier without retraining | minutes |
| `uv run ats errors --no-overlap` | Write `results/errors.csv` (the app pipeline's answer per test pair) and `results/error_groups.csv` (error rate by label, length, overlap) | under 1 min once cached |

Records land in `results/no_overlap/` (fair split) and `results/experiments/` (old split); the app reads them from there.

### 5. Test it

| Command | What it checks |
|---|---|
| `uv run pytest -m "not models and not data"` | Python tests that need no downloads (about 1.5 min) |
| `uv run pytest` | All Python tests, including ones that load the real models and datasets |
| `uv run ruff check` | Python lint |
| `npm run lint; npm run typecheck; npm test` (in `web/`) | Frontend lint, types and component tests |
| `npm run e2e -- --project mocked` (in `web/`) | Browser tests against a fake backend |
| `$env:LIVE = 1; npm run e2e -- --project live` (in `web/`, with `ats serve` running) | Browser tests against the real app: analyzes the sample and uploads a file |

## Code

### Where things are

| What | File | Main functions |
|---|---|---|
| `ats` command | `src/ats_analyzer/cli.py` | `run_analyze`, `run_evaluate`, `run_experiment`, `run_errors`, `run_serve` |
| Web server | `src/ats_analyzer/api.py` | `analyze_pair`, `results`, `experiments`, `presets` |
| Step 1: requirements, resume lines, skills | `src/ats_analyzer/extract.py` | `segment_job`, `segment_resume`, `extract_entities`, `keyword_overlap` |
| Steps 2 and 3: find and re-rank resume lines | `src/ats_analyzer/match.py` | `load_models`, `retrieve`, `rerank` |
| Steps 4 and 5, one pair end to end | `src/ats_analyzer/report.py` | `requirement_status`, `pipeline_features`, `final_probabilities`, `build_report`, `trained_fit`, `analyze` |
| Trained classifier | `src/ats_analyzer/train.py` | `resume_disjoint_split`, `train_classifier`, `predict_probs`, `classifier_metrics` |
| Pipeline scoring and tuning | `src/ats_analyzer/evaluate.py` | `compute_raws`, `primary_metrics`, `fit_final_step`, `tune_config`, `run` |
| Experiments | `src/ats_analyzer/experiments.py` | `fair_pairs`, `run_pipeline`, `run_finetune`, `run_skill_extractors`, `run` |
| Error analysis | `src/ats_analyzer/errors.py` | `error_rows`, `error_groups`, `run` |
| Datasets and skill list | `src/ats_analyzer/data.py` | `load_fit_pairs`, `build_skill_dictionary` |
| PDF and text upload | `src/ats_analyzer/documents.py` | `read_document` |
| Web app | `web/src/pages/` | `Analyze.tsx`, `Results.tsx`, `Experiments.tsx` |
| Tests | `tests/`, `web/src/**/*.test.tsx`, `web/e2e/` | |

More detail per file: [docs/STRUCTURE.md](docs/STRUCTURE.md).

### Original source

No starter code: everything in `src/`, `web/` and `tests/` was written for this project, so every file above is ours. It builds on these libraries, models and datasets:

- Pretrained models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5), [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), [DeBERTa-v3-base NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-base), [DeBERTa-v3-large NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli), [JobBERT skills](https://huggingface.co/jjzha/jobbert_skill_extraction), [ESCOXLM-R skills](https://huggingface.co/jjzha/escoxlmr_skill_extraction), [spaCy en_core_web_sm](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
- Data: [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (labeled pairs, training and test), [nonameee12233/job-resume-matching](https://huggingface.co/datasets/nonameee12233/job-resume-matching) (skill list)

### Trained models

| Model | Base model | Trained on | Size |
|---|---|---|---|
| DeBERTa-v3-large, LoRA (the app's classifier) | [MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | 2,574 fair-split training pairs from [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) | 1.7 GB |
| DeBERTa-v3-base (Experiment 1) | [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base) | the same pairs | 712 MB |

The trained weights are too large for the repository. `uv run ats train` rebuilds the app's classifier from its base model.

Layers: MiniLM 6, DeBERTa-v3-base 12, DeBERTa-v3-large and BGE-large 24. All models are pretrained transformers; none is trained from scratch.

### Prompts

None. No model in this project takes a written prompt.

### Software

Python 3.12.15, PyTorch 2.14.1 with CUDA 12.6 (CPU also works, only slower), transformers 5.25.0, sentence-transformers 6.3.0, PEFT 0.22.0, spaCy 3.8.18 with en_core_web_sm 3.8.0, scikit-learn 1.9.1, pandas 3.1.2, FastAPI 0.165.0. Web: Node 22.12, React 19.3, Vite 8.4, Recharts 3.11. Exact versions: `uv.lock` and `web/package-lock.json`.

## Limitations

- Requirement splitting and skill matching follow fixed rules and miss some formats.
- PDFs with several columns can come out scrambled; the Analyze page lets you fix the text.
- The labels are noisy, and the fair test set is small (426 pairs).
- Not checked for unfairness to any group.
