# Resume ATS Analyzer

CSE354 NLP project. Give it a resume and a job description, and it shows which job requirements the resume actually proves, which are only similar in wording, and which are missing, plus an overall fit label (No Fit, Potential Fit, Good Fit). It also records how much each NLP model adds, across two rounds of experiments.

This is a course project. Its scores are not a basis for real hiring decisions.

## How the app works

The app gives two answers side by side:

1. **A requirement-by-requirement check (our pipeline).** It splits the job into requirements and looks for a resume line that proves each one, like a recruiter ticking boxes. Its models are used as downloaded ("zero-shot"); only a few cut-offs are tuned on training data. This explains *why* a resume fits.
2. **A trained classifier.** One model reads the whole job and resume at once and predicts the fit label with a confidence for each.

```mermaid
flowchart TB
    JD[/"Job description"/] --> REQ["1 · spaCy: split into requirements, find skills"]
    RS[/"Resume"/] --> LIN["1 · spaCy: split into lines, find skills"]
    REQ --> RET["2 · Embeddings: 5 closest resume lines per requirement"]
    LIN --> RET
    RET --> RR["3 · Re-ranker: most relevant line first"]
    RR --> NLI{"4 · NLI: does a line prove the requirement?"}
    NLI -->|yes| COV(["covered"])
    NLI -->|close line or same skill| PAR(["partial"])
    NLI -->|no| MIS(["missing"])
    COV & PAR & MIS --> SC["5 · Score: 100 × (0.7 × coverage + 0.3 × skill overlap) → label"]
    JD & RS --> CLF["Trained classifier: reads both together"]
    SC & CLF --> OUT[["Analyze page: score, label, evidence table, missing skills, classifier prediction"]]
```

**Pages.**
- **Analyze:** paste, upload, or pick a resume and a job from the sample library (with a full-text preview of each), then see the score, every requirement with its evidence line, the missing qualifications, and the classifier's prediction.
- **Results:** how the pipeline and each of its tools score on the test set.
- **Experiments:** every model and training attempt we ran, Experiment 1 vs Experiment 2, the wrong-job test, and training curves.

## Models

Each step can use a different model. These are the current choices; the alternatives are tested in Experiment 2, and the best one for each step is kept.

| Step | Current model | Size | Also tested in its place |
|---|---|---|---|
| 1. Read the text | spaCy `en_core_web_sm` + skill list | small | two job-ad skill taggers (`jjzha/jobbert_skill_extraction`, `jjzha/escoxlmr_skill_extraction`) |
| 2. Find candidate lines | `BAAI/bge-large-en-v1.5` | 335M | MiniLM (22M), MPNet (110M), mxbai-embed-large (335M) |
| 3. Re-rank | `BAAI/bge-reranker-v2-m3` | 568M | MiniLM re-ranker (22M), mxbai-rerank-large (435M) |
| 4. Check the evidence | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M | MiniLM NLI, DeBERTa-v3-base NLI (184M) |
| Trained classifier | the same DeBERTa-v3-large, fine-tuned with LoRA | 435M | MiniLM (22M), JobBERT (110M), BGE-reranker (568M) |

**How a winner is picked.** A model replaces the current one only if it beats it by more than 0.03 macro-F1 without getting fewer hand-written requirements right; a tie keeps the current model. The evidence checker stays DeBERTa-v3-large unless something clearly beats it. Choices are made on training and practice data; the test set is only used to report the final numbers.

## Data

| Part | Pairs | Used for |
|---|---|---|
| Training | 5,022 | Teaching the trained models and tuning the pipeline's cut-offs |
| Practice (validation) | 1,219 | Picking the best training pass and the best settings |
| Test | 1,759 | Final scores only |

All pairs come from `cnamuangtoun/resume-job-description-fit`. Test is the dataset's own test split; its training split is divided 80/20 by job, so **no job appears in more than one part**. `nonameee12233/job-resume-matching` supplies the skill list and the skill-finding check. `samples/synthetic/` holds 15 hand-written pairs (5 jobs × good, potential, and no-fit resumes) with known answers per pair and per requirement; they are only used for checking.

**Scores.** Overall (macro-F1, each label counted equally; guessing ≈ 0.33) is the main number. Good above bad (ROC-AUC) is how often a Good Fit pair scores above a No Fit pair (coin flip = 0.5). Differences under about 0.03 are within noise on 1,759 pairs. The **wrong-job test** re-scores the test pairs with shuffled jobs: a model that really reads the job should drop.

## Experiments

### Experiment 1 vs Experiment 2

Experiment 2 replaced every model with a larger one. Model by model:

| Step | Experiment 1 model | Size | Experiment 2 model | Size | What changed |
|---|---|---|---|---|---|
| 1. Find skills | spaCy `en_core_web_sm` + skill list | small | same, compared with `jjzha/jobbert_skill_extraction` and `jjzha/escoxlmr_skill_extraction` | small, 110M, 280M | Skill taggers tested against the list |
| 2. Find candidate lines | `sentence-transformers/all-MiniLM-L6-v2` | 22M | `BAAI/bge-large-en-v1.5` | 335M | 15× larger embedding model |
| 3. Re-rank | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22M | `BAAI/bge-reranker-v2-m3` | 568M | 26× larger re-ranker |
| 4. Check the evidence | `cross-encoder/nli-MiniLM2-L6-H768`, then `cross-encoder/nli-deberta-v3-base` | 82M, 184M | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M | Larger NLI model trained on five NLI datasets |
| Trained classifier | `cross-encoder/nli-deberta-v3-base`, every weight trained | 184M | the DeBERTa-v3-large NLI model, trained with LoRA | 435M | 2.4× larger; LoRA so it fits a 6 GB GPU |
| Train / practice split | 85 / 15 | | 80 / 20 by job | | No job shared between parts |
| How models were compared | each run once on all test pairs | | one model swapped at a time on the same 400 test pairs, winners then on all pairs | | Any score change comes from the swapped model |

### Results so far

| Experiment | Overall (macro-F1) | Good above bad (ROC-AUC) | Hand-written pairs right | Hand-written requirements right |
|---|---|---|---|---|
| **Experiment 1** | | | | |
| Pipeline, untrained (MiniLM) | 0.387 | 0.592 | 11 of 15 | 62% |
| Pipeline, bigger evidence checker (DeBERTa-v3-base NLI) | - | - | 11 of 15 | 67% |
| Pipeline with learned weights | 0.400 | 0.608 | - | - |
| Classifier: DeBERTa-v3-base | 0.430 | 0.665 | 8 of 15 | - |
| **Experiment 2** | | | | |
| Pipeline, untrained (large models) | *queued* | *queued* | 12 of 15 | **79%** |
| Classifier: DeBERTa-v3-large | *training* (practice after pass 1: 0.370 / 0.690) | | | |
| Pipeline model swaps, skill finding, other classifiers | *queued* | | | |
| **Baselines** | | | | |
| Word-count model, resume only (never reads the job) | 0.441 | 0.670 | - | - |
| Word-count model, resume and job | 0.436 | 0.647 | - | - |
| Random guessing | 0.301 | 0.485 | - | - |

The Experiments page shows the same tables, filled in automatically as each run finishes.

### What we learned

- **The answers mostly follow the resume, not the job.** 99.9% of test resumes also appear in training, so a word-count model that never reads the job (0.441) beats most real models. The wrong-job test shows which models actually read the job: Experiment 1's DeBERTa-v3-base fell from 0.430 to 0.341 with the wrong job.
- **The labels are noisy.** The same resume gets its usual label only 57% of the time across jobs, which caps every model's score.
- **Bigger pipeline models find evidence better.** On the hand-written resumes, requirement status went from 62% (MiniLM) to 79% (large models).
- **Training the large classifier needed three fixes.** The downloaded model is stored in float16, which made the optimizer turn every weight into NaN on the first update; it is now loaded in float32. Updates with a non-finite gradient are now skipped and counted. And the model's NLI output layer was in the wrong order for our labels (No Fit started on "entailment"), so it began training believing the opposite; reordering it raised the untrained ROC-AUC from 0.40 to 0.52 and the first-pass practice score from 0.242 to 0.370.

### How the classifier is trained

The job and resume are joined (`[CLS] job [SEP] resume [SEP]`) and cut to 512 tokens. LoRA trains small rank-16 add-on matrices on every linear layer plus the output layer, which lets the 435M model train in about 3.5 GB. Settings: 3 passes, 16 pairs per update, learning rate 0.0001 with warm-up, AdamW, label-weighted loss, bfloat16 math. The pass with the best practice macro-F1 is merged and saved, then scored once on the test pairs, the wrong-job pairs, and the hand-written pairs. A checkpoint is saved every 40 updates, so an interrupted run continues where it stopped.

## Setup and usage

Needs [uv](https://docs.astral.sh/uv/) (Python 3.12, CUDA 12.6 PyTorch; CPU works, only slower). Keep the virtual environment outside OneDrive:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\venvs\cse354"
```

```powershell
uv sync
```

Build the web app once, then serve it on http://127.0.0.1:8000:

```powershell
cd web; npm install; npm run build; cd ..
```

```powershell
uv run ats serve
```

Other commands:

| Command | What it does |
|---|---|
| `uv run ats analyze samples/resume.txt samples/job.txt` | Analyze one pair from the command line |
| `uv run ats evaluate --tune` | Score the pipeline and re-tune its cut-offs on training data |
| `uv run ats train` | Train the classifier (about 2.5 hours on a laptop RTX 3060) |
| `uv run ats experiment <name>` | Run one experiment, for example `tfidf_both`, `screen_bi_mpnet`, `finetune_minilm` |
| `uv run pytest` and `uv run ruff check` | Python tests and lint |
| `npm run lint; npm run typecheck; npm test; npm run e2e` (in `web/`) | Frontend lint, types, component tests, and Playwright browser tests |

## Limitations

- Requirement splitting and skill matching are rule-based and miss some formats.
- PDF extraction can scramble multi-column resumes; the Analyze page lets you fix the text first.
- The dataset's labels are coarse and noisy, and resumes repeat between training and test.
- Hiring tools can encode bias. This project does not audit for it.
