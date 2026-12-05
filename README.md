# Resume ATS Analyzer

CSE354 NLP project. Given a resume and a job description, it shows which job requirements the resume actually supports, which are only similar in wording, and which are missing, and gives an overall compatibility score. It also measures how much each NLP model adds.

It gives two answers side by side:

1. **A requirement-by-requirement check (our pipeline).** It splits the job into requirements and looks for a resume line that proves each one. It uses its AI models as released, without training them on this task ("zero-shot"); only a few settings (two cut-off scores, two confidence thresholds, the weight of requirement coverage in the score, and how the requirement is worded for the evidence checker) are chosen using training data. This is what explains *why* a resume fits or not.
2. **A trained AI model (ModernBERT-large, already trained on NLI).** It reads the whole resume and job at once and predicts No Fit, Potential Fit, or Good Fit, with how sure it is of each. It was trained on labeled examples because the pipeline alone scored only a little better than guessing. It has the highest overall score in the project (0.456, against 0.361 for the large-model pipeline), but its lead over the simple word-count baseline (0.441) is within test noise; its reliable gain is the order score. A third answer blends it with the simpler models and gives the best ranking quality (good above bad 0.767, order 0.423 for the version picked on validation data; 0.785 and 0.444 when the pipeline's scores are added too), clearly above every single model, though its overall score is no better (see [Improvements after the main run](#improvements-after-the-main-run)).

Every experiment that led here is recorded and shown in the app (see [Experiments](#experiments)).

This is a course project. Its scores are not a basis for real hiring decisions.

## How a job description and a resume are compared

The app never compares the two documents as one blob. It breaks the job description into its individual requirements and checks each one against the resume's lines, like a recruiter ticking boxes. In parallel, a trained model reads both documents whole and gives its own overall verdict.

```mermaid
flowchart TB
    JD[/"Job description"/]
    RS[/"Resume"/]

    subgraph A["Path A: check each requirement (zero-shot pipeline)"]
        REQ["Step 1 · spaCy<br/>split the job into requirements<br/>and find the job's skills"]
        LIN["Step 1 · spaCy<br/>split the resume into lines<br/>and find its skills"]
        RET["Step 2 · Embeddings (BGE-large)<br/>for each requirement, pick the 5 resume lines<br/>closest in meaning"]
        RR["Step 3 · Re-ranker (Qwen3-Reranker-0.6B)<br/>read requirement + line together,<br/>put the most relevant line first"]
        NLI{"Step 4 · NLI (DeBERTa-v3-large)<br/>does one of the 5 lines<br/>prove the requirement?"}
        COV(["covered"])
        PAR(["partial"])
        MIS(["missing"])
        CS["Coverage<br/>(covered + ½ × partial) ÷ requirements"]
        KW["Keyword overlap<br/>job skills found in the resume ÷ job skills"]
        SC["Step 5 · Score<br/>100 × (0.8 × coverage + 0.2 × overlap)"]
        LB(["Below 33.1: No Fit<br/>33.1 to 44.29: Potential Fit<br/>44.29 and up: Good Fit"])
    end

    subgraph B["Path B: trained classifier"]
        DB["ModernBERT-large NLI, fine-tuned on this dataset<br/>reads job + resume together<br/>(first 2,048 tokens)"]
        PR(["Chance of No Fit / Potential Fit / Good Fit"])
    end

    OUT[["Analyze page<br/>score and label, requirement table with evidence,<br/>missing qualifications, classifier prediction"]]

    JD --> REQ
    RS --> LIN
    REQ --> RET
    LIN --> RET
    RET --> RR --> NLI
    NLI -->|"yes, 40%+ sure"| COV
    NLI -->|"no, but a close line<br/>or the same skill is listed"| PAR
    NLI -->|"no"| MIS
    COV --> CS
    PAR --> CS
    MIS --> CS
    REQ --> KW
    LIN --> KW
    CS --> SC
    KW --> SC
    SC --> LB --> OUT
    JD --> DB
    RS --> DB
    DB --> PR --> OUT

    classDef input fill:#e8f0fe,stroke:#4c78a8,color:#111
    classDef model fill:#fff4e5,stroke:#f58518,color:#111
    classDef good fill:#e6f4ea,stroke:#2e7d32,color:#111
    classDef mid fill:#fff8e1,stroke:#f9a825,color:#111
    classDef bad fill:#fdecea,stroke:#c62828,color:#111
    class JD,RS input
    class REQ,LIN,RET,RR,NLI,DB model
    class COV good
    class PAR mid
    class MIS bad
```

### A real example

This is the app's actual output for a short data engineer job and resume, from one run on 2026-12-04 with the earlier small models (MiniLM pipeline, DeBERTa-v3-base classifier). The steps are the same with the current models; the exact numbers will differ.

```mermaid
flowchart LR
    subgraph J["Job description: 4 requirements"]
        R1["3+ years of Python<br/>and experience with AWS"]
        R2["Bachelor's degree<br/>in Computer Science"]
        R4["Strong SQL skills<br/>for analytics"]
        R3["Experience with<br/>Kubernetes"]
    end
    subgraph C["Resume"]
        L1["Built Python data pipelines<br/>on AWS Lambda for 4 years"]
        L2["B.S. in Computer Science, 2019"]
        L3["Skills: Python, SQL, Docker, AWS"]
        X["no line about Kubernetes"]
    end
    R1 ==>|"covered: line proves it, 83% sure"| L1
    R2 ==>|"covered: line proves it, 67% sure"| L2
    R4 -.->|"partial: SQL is listed,<br/>but no line proves it"| L3
    R3 -.->|"missing: best line proves it 1%"| X

    classDef good fill:#e6f4ea,stroke:#2e7d32,color:#111
    classDef mid fill:#fff8e1,stroke:#f9a825,color:#111
    classDef bad fill:#fdecea,stroke:#c62828,color:#111
    class R1,R2 good
    class R4 mid
    class R3 bad
```

| | Calculation | Result |
|---|---|---|
| Coverage | (2 covered + ½ × 1 partial) ÷ 4 requirements | 0.625 |
| Keyword overlap | 4 of the job's 6 skills found in the resume (aws, python, sql, and "science", a false match from "Computer Science"; kubernetes and analytics missing) | 0.667 |
| Score | 100 × (0.7 × 0.625 + 0.3 × 0.667) | **63.75 → Good Fit** |
| Trained DeBERTa | reads both documents whole | **Good Fit 54%**, No Fit 31%, Potential Fit 15% |

## Pipeline

### The models at a glance

| Step | Method | Model | Size |
|---|---|---|---|
| 1. Read the text | spaCy rules + skill list | `en_core_web_sm`, skill list built from `cv.csv` | small |
| 2. Find candidate lines | Sentence embeddings (SBERT-style bi-encoder), requirements sent with the model's own instruction prefix | `BAAI/bge-large-en-v1.5` | 335M |
| 3. Re-rank them | Cross-encoder re-ranker (reads a task instruction) | `tomaarsen/Qwen3-Reranker-0.6B-seq-cls` | 600M |
| 4. Check the evidence | NLI (natural language inference) | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M |
| 5. Score | Fixed formula | none | - |
| Separate | Trained fit classifier | `tasksource/ModernBERT-large-nli` (already trained on NLI), fine-tuned here with LoRA (see [How the classifier is fine-tuned](#how-the-classifier-is-fine-tuned)) | 395M |

Steps 1 to 5 are the "zero-shot" pipeline: its models are used as downloaded and never trained on this dataset. The models are chosen to run on an 8 GB GPU (RTX 5060 Ti, about 6 GB free with desktop apps open) and all three load in half precision; one analysis takes a few seconds. This model set was decided by screening runs that swapped one model at a time: the Qwen3 re-ranker replaced `BAAI/bge-reranker-v2-m3`, while Qwen3-Embedding-0.6B (step 2) and a zero-shot NLI model (step 4) were tried and rejected (see [Experiment 3](#experiment-3-the-8-gb-model-set-and-final-results)). The ModernBERT classifier is the only model trained in this project, and it runs next to the pipeline instead of replacing a step.

The project started with much smaller models (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L6-v2`, `nli-MiniLM2-L6-H768`, and a fine-tuned `nli-deberta-v3-base`, 22M to 184M parameters). They were replaced by the models above; their recorded scores stay in [Experiments](#experiments) for comparison.

### Exactly what happens when you click Analyze

Example used below: the job says *"3+ years of Python and experience with AWS"*, and the resume has the line *"Built Python data pipelines on AWS Lambda for 4 years"*.

**Step 1. Split and tag the text (spaCy).**
1. The job description is cleaned and split into sentences. Headings, lines ending in `:`, the job title line, and company boilerplate (equal-opportunity text, salary, benefits, links) are dropped.
2. A sentence is kept as a **requirement** if it has a requirement cue (for example "must", "required", "experience", "years", "degree", "skills", "proficient", "preferred", "strong", or a degree name like "BS") or if it is a short line that names a known skill.
3. The resume is split into **lines** (one bullet or sentence each), remembering which section (Experience, Education, Skills) each came from.
4. Both texts are tagged for skills (matched against a dictionary of about 3,700 skills built from `cv.csv`), degrees, certifications, years of experience, and organizations.

**Step 2. Find the 5 most similar resume lines for each requirement (SBERT).**
1. Every requirement and every resume line is turned into a vector of 1,024 numbers that captures its meaning.
2. For each requirement, the 5 resume lines whose vectors are closest (cosine similarity) are kept. This is fast but rough: it finds lines about the same topic, not lines that prove the requirement.

**Step 3. Re-rank those 5 lines (cross-encoder).**
1. The requirement and each of its 5 lines are read together, word by word, by a model trained to judge whether a passage answers a query.
2. Each pair gets a relevance score, and the 5 lines are re-ordered so the most relevant is first. In the example, the Python-on-AWS line moves to the top.

**Step 4. Check whether a line proves the requirement (NLI).**
1. For each of the 5 lines, the NLI model reads the line (together with the lines just before and after it, so a bullet that continues a sentence is not cut off) as a premise and the requirement, worded exactly as written, as a claim. It gives three probabilities: **entails** (the text proves it), **contradicts**, or **neutral** (related but not proof).
2. If any line entails the requirement with probability 0.4 or more, the requirement is **covered**, and that line is shown as the evidence.
3. If not, it is **partial** when the best re-ranker score is 0.05 or more or the requirement's skill appears anywhere in the resume, and **missing** otherwise.

**Step 5. Score and label.**
1. Requirement coverage = (covered + half of partial) / number of requirements.
2. Keyword overlap = share of the job's skills that also appear in the resume.
3. Score = `100 * (0.8 * coverage + 0.2 * keyword overlap)`.
4. Score below 33.1 is **No Fit**, 33.1 to 44.29 is **Potential Fit**, 44.29 or more is **Good Fit**. These two cut-offs, the 0.4 and 0.05 thresholds, and the 0.8 coverage weight were picked by trying combinations on 1,000 training pairs and keeping the one with the best overall score (macro-F1). They are in `src/ats_analyzer/config.json` and are re-chosen the same way whenever the models change (`uv run ats evaluate --tune`).
5. The missing-qualifications list is every missing requirement plus every job skill not found in the resume.

**Separately: the trained classifier (ModernBERT-large NLI).**
1. The job and the resume are joined into one input. If together they are longer than 2,048 tokens (about 1,500 words), the longer one is cut down first.
2. The model reads both at once and outputs three probabilities that add up to 100%: No Fit, Potential Fit, Good Fit.
3. The highest one is its answer. The app shows it next to the pipeline's score.

### How the classifier is fine-tuned

Fine-tuning means taking a model that already understands English and teaching it one new task with labeled examples. Here the task is: given a job and a resume, answer No Fit, Potential Fit, or Good Fit.

**The starting model.** `tasksource/ModernBERT-large-nli` (395M parameters, 2,048-token context in training here; the architecture supports 8,192). ModernBERT-large is a recent encoder that reads long inputs well, and this version was already trained on many NLI datasets to decide whether one text proves, contradicts, or is unrelated to another. That is close to our task, so it starts with a useful skill. Its 3-way NLI output layer is reused as our 3-way fit output: before training, the output rows are reordered so that entailment becomes Good Fit, neutral becomes Potential Fit, and contradiction becomes No Fit (the same is done for a DeBERTa NLI base, such as `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, the earlier starting model).

**The data.** The 5,022 training pairs and 1,219 validation pairs from [How the data is split](#how-the-data-is-split). The 1,759 test pairs are never seen during training.

**Each training example.**
1. The job and the resume are joined into one input: `[CLS] job [SEP] resume [SEP]`.
2. The input is cut to 2,048 tokens. The median pair is about 1,470 tokens, so most pairs fit whole; when one does not, the longer text is trimmed first. (The earlier DeBERTa classifier was limited to 512 tokens and saw roughly the first 250 tokens of each.)
3. The model outputs three numbers, turned into three probabilities, and is told the correct label.

**LoRA: how a 395M model trains on an 8 GB GPU.** Normal fine-tuning updates every weight and needs several GB just for the weights, their gradients, and the optimizer's memory. LoRA (low-rank adaptation) freezes the original weights and adds small trainable matrices (rank 16) next to every linear layer; only those and the output layer are trained. That cuts the trainable part to a few percent of the model. At the end the small matrices are merged back into the model, so the saved model is a normal ModernBERT-large with no extra parts.

**Training settings.**

| Setting | Value | Why |
|---|---|---|
| Passes over the data (epochs) | 2 | The best pass is kept, so extra passes cannot make the saved model worse |
| Pairs per update | 16 (2 at a time, 8 steps of gradient accumulation) | Fits 2,048 tokens in memory while keeping updates stable |
| Learning rate | 0.0001, warmed up over the first 10% of updates, then lowered linearly to 0 | LoRA layers start at zero and need a larger rate than full fine-tuning |
| Optimizer | AdamW, weight decay 0.01, gradients clipped at 1.0 | Standard for transformer fine-tuning |
| Stored weights | The model is loaded in float32, even though the downloaded copy is stored in float16 | In float16, Adam's running averages underflow to zero and then divide by zero; in the first full run this turned every weight into NaN on the first update. A later run that only made the trained part float32 still scored low, so now the whole model is float32, as this recipe intends |
| Output layer | Starts from the NLI model's own output layer, reordered so Good Fit begins as entailment, Potential Fit as neutral and No Fit as contradiction | The downloaded order is entailment, neutral, contradiction, which put No Fit on the entailment row: before training that scored ROC-AUC 0.40 on 400 practice pairs (backwards), against 0.52 after reordering |
| Bad updates | An update whose gradient is not a finite number is skipped and counted (`skipped_steps` in the record); the log shows the average loss and the skip count at every checkpoint | A safety net, so one bad batch cannot ruin the weights, and a visible warning if many updates go wrong |
| Loss | Cross-entropy, weighted by label so each label counts equally | About half the pairs are No Fit; without weights the model learns to say No Fit |
| Precision | bfloat16 for the math, float32 for the stored weights | About twice as fast with the same results |
| Memory saving | Gradient checkpointing (recompute instead of store) | Needed to fit 2,048 tokens on 8 GB |
| LoRA | rank 16, alpha 32, dropout 0.1, on all linear layers | Common settings that work well for classification |
| Seed | 0 | Same split and same order every run |

**Choosing the final model.**
1. After each pass, the model scores the 1,219 validation pairs.
2. The pass with the best validation macro-F1 is merged and saved; a later pass replaces it only if it does better.
3. After the last pass, that saved model scores the 1,759 test pairs once, then the same pairs with wrong jobs, then the 15 hand-written pairs. All of it goes into `results/experiments/finetune_modernbert_nli.json` with the per-pass history.

**Interruptions.** Every 40 updates the trainable weights, optimizer, learning-rate schedule, and history are saved. Running `uv run ats train` again with the same settings continues from that point.

## Setup

Needs [uv](https://docs.astral.sh/uv/). The project pins Python 3.12 and the CUDA 12.8 build of PyTorch (needed for RTX 50-series cards); it also runs on CPU, only slower.

This folder is inside OneDrive, so keep the virtual environment outside it (it is several GB). In PowerShell, set this once per terminal, or add it to your user environment variables:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\venvs\cse354"
```

```powershell
uv sync
```

The first run downloads about 300 MB of models and about 200 MB of datasets from Hugging Face.

## Usage

Web app (Analyze, Results, and Experiments pages, served on http://127.0.0.1:8000 only). Build the frontend once, then start the server:

```powershell
cd web; npm install; npm run build; cd ..
```

```powershell
uv run ats serve
```

For frontend development, run `uv run ats serve` in one terminal and `npm run dev` in `web/` in another, then open http://localhost:5173.

Command line:

```powershell
uv run ats analyze samples/resume.txt samples/job.txt --out report.json
```

Evaluation (writes `results/`; `--tune` re-selects thresholds on the train split and saves them to `config.json`):

```powershell
uv run ats evaluate --tune
```

Quick evaluation on a sample:

```powershell
uv run ats evaluate --sample 200
```

Write the requirement pairs to label by hand (`data/gold_requirements_to_label.csv`, about 250 rows from 70 test pairs, balanced across high, middle, and low NLI entailment plus hard negatives). Fill in `label` (`supported` or `not supported`) and `vocab_only` (`True` when the evidence only shares words with the requirement), save the result as `data/gold_requirements.csv`, and the next `ats evaluate` or pipeline experiment scores the models on it. `ats evaluate` no longer overwrites the labeling file:

```powershell
uv run ats gold-candidates --pairs 70 --target 250
```

Train the fit classifier (needs a CUDA GPU; it targets an RTX 5060 Ti with 8 GB, about 6 GB free). It saves a resumable checkpoint every 40 updates, so if it is interrupted, run the same command again and it continues where it stopped. The model is saved to `%LOCALAPPDATA%\cse354\fit-classifier-modernbert` (override with `ATS_MODEL_DIR`), and the record goes to `results/experiments/finetune_modernbert_nli.json`:

The Experiment 2 classifier (DeBERTa-v3-large with LoRA, 512 tokens; about 45 minutes per pass on a laptop RTX 3060 with 6 GB) can still be trained with `uv run ats experiment finetune_deberta_large`. It saves to `%LOCALAPPDATA%\cse354\fit-classifier-large` and records `results/experiments/finetune_deberta_large.json`.

```powershell
uv run ats train
```

Run one named experiment (`resume_lookup`, `tfidf_resume`, `tfidf_both`, `stacked_scores`, `pipeline_large`, `pipeline_8gb`, `finetune_deberta_large`, `finetune_modernbert_nli`, `ensemble_modernbert`, and the `screen_*` model swaps such as `screen_bge_large`, `screen_bi_qwen3`, `screen_cross_qwen3`, `screen_nli_zeroshot`):

```powershell
uv run ats experiment tfidf_both
```

Blend ModernBERT with the simpler models (`ensemble_modernbert`). It fits a logistic regression on ModernBERT's validation pairs, scores the test pairs, and saves each model's test predictions to `results/predictions/*.csv` (one file per model) next to the usual `results/experiments/ensemble_modernbert.json`. It uses ModernBERT's cached probabilities (computed from the saved model the first time) and the cached pipeline outputs, so run `finetune_modernbert_nli` and `pipeline_8gb` first:

```powershell
uv run ats experiment ensemble_modernbert
```

Confidence intervals (`uv run ats bootstrap`). Reads every `results/predictions/*.csv` and writes `results/bootstrap.csv` (a 95% interval for each model's overall score, good-above-bad, and order score) and `results/bootstrap_pairs.csv` (the interval for the difference between selected pairs of models). It resamples whole jobs 2,000 times (`--n` to change the count, `--seed` for the random seed) and is quick, with no GPU needed:

```powershell
uv run ats bootstrap
```

Python tests and lint:

```powershell
uv run pytest
```

```powershell
uv run ruff check
```

Frontend checks (in `web/`): lint, type-check, component tests, and Playwright end-to-end tests with mocked API responses. Install the browser once with `npx playwright install chromium`:

```powershell
cd web; npm run lint; npm run typecheck; npm test; npm run e2e; cd ..
```

Live end-to-end tests against the running server (start `uv run ats serve` first):

```powershell
cd web; $env:LIVE = "1"; npx playwright test --project=live; cd ..
```

## Datasets

| Dataset | Use |
|---|---|
| `cnamuangtoun/resume-job-description-fit` | Primary benchmark: 1,759 test pairs labeled No Fit / Potential Fit / Good Fit |
| `nonameee12233/job-resume-matching` | Skill dictionary (`cv.csv`), skill extraction check (`job.csv`), secondary ranking benchmark (`matches.csv`) |
| `0xnbk/resume-ats-score-v1-en` | Not used. Its text is a resume and job description joined by `SEP`, and its `ats_score` falls into three bands that match the primary dataset's labels exactly, so it is the same data with the label turned into a number |

The secondary benchmark's `final_score` is itself built from embedding similarity and skill overlap, so the SBERT and keyword scorers are partly graded against their own kind of signal. Treat that table as supporting evidence only.

## How the data is split

All 8,000 labeled pairs come from `cnamuangtoun/resume-job-description-fit`. They are split three ways, and **no job description appears in more than one part**, so every score is on jobs the model has never seen.

| Part | Pairs | Share | Jobs | No / Potential / Good Fit | Used for |
|---|---|---|---|---|---|
| Training | 5,022 | 63% | 224 | 2,562 / 1,280 / 1,180 | Teaching the trained models |
| Validation (practice set) | 1,219 | 15% | 56 | 581 / 276 / 362 | Picking the best training pass; never trained on |
| Test | 1,759 | 22% | 71 | 857 / 444 / 458 | Final scores, used once per model |

How it is made:

1. **Test** is the dataset's own official test split, kept as is so every experiment is scored on the same 1,759 pairs.
2. The dataset's official training split (6,241 pairs) is divided **80% training / 20% validation by job**: 20% of its jobs, with all their pairs, become the validation set (`GroupShuffleSplit`, seed 0). Because whole jobs move together, the pair counts are close to, not exactly, 80/20.
3. The same seed always gives the same split.

The large DeBERTa-v3 model uses this 80/20 split. The earlier base DeBERTa-v3 run used 85/15 (5,270 / 971 pairs); its test set is the same.

Resumes are a different story: 99.9% of test resumes also appear in training. That is a property of the dataset, which is why every experiment also gets the wrong-job test (see [Experiments](#experiments)).

### How much testing is enough

- **The 1,759 test pairs are the main test.** With that many pairs, a score like accuracy is accurate to about ±2 percentage points (95% confidence). Two models whose overall scores differ by less than about 0.02 to 0.03 should be treated as tied.
- **The wrong-job test** re-scores the same 1,759 pairs with shuffled jobs, to prove a model reads the job.
- **The 15 hand-written pairs** are a sanity check you can read, not a measurement: one pair is almost 7 percentage points.
- **Never tune on the test set.** Settings and the best training pass are chosen on the validation set; the test set is scored once at the end.

## Hand-written resumes with known answers

`samples/synthetic/` has five job descriptions (data engineer, registered nurse, marketing manager, staff accountant, frontend developer), each with a good, a potential, and a no-fit resume. `labels.csv` gives the expected fit label of each pair and `requirement_labels.csv` the expected status (covered, partial, missing) of every requirement. `ats evaluate` scores the analyzer against them; they are never used for tuning. You can also paste or upload any of them on the Analyze page.

These were written for this project by the same author as the analyzer, so they are a readable sanity check, not an unbiased benchmark.

## How to tell how good the model is

Open the Results and Experiments pages (`uv run ats serve`). Four scores are used everywhere:

| Score | Question it answers | Random guessing | Perfect |
|---|---|---|---|
| **Overall score (macro-F1)** | How often is each answer right, with No, Potential, and Good Fit counted equally? | about 0.33 | 1.0 |
| **Good above bad (ROC-AUC)** | Shown one Good Fit and one No Fit pair, how often does the Good Fit get the higher score? | 0.5 (coin flip) | 1.0 |
| **Accuracy** | What share of pairs get the right answer? | 0.33; always answering No Fit gets 0.49 | 1.0 |
| **Order (Spearman)** | Do scores rise from No Fit to Potential to Good Fit? | 0 | 1.0 |

Accuracy is easy to inflate here because about half the pairs are No Fit, so the overall score (macro-F1) is the fairest single number.

- **Results page:** the pipeline's scores next to the guessing baselines, each tool scored on its own, where it goes wrong, and the hand-written resumes.
- **Experiments page:** every model we tried, the wrong-job test, and the training curves.

The same numbers are in `results/results.md` and `results/experiments/`.

## Hand-labeled requirement pairs

No public dataset labels individual requirements, so the claim that NLI separates real evidence from similar wording needs a small hand-labeled set. `ats gold-candidates` writes `data/gold_requirements_to_label.csv` with about 250 requirement and evidence pairs, with a `note` column for your comments. Fill in `label` (`supported` or `not supported`) and `vocab_only` (`True` when the pair shares words but the evidence does not prove the requirement), save it as `data/gold_requirements.csv`, and rerun `ats evaluate`. The results then include a `gold.csv` table.

**The set we built.** The 250 candidate pairs were sampled across low, middle, and high NLI scores and labeled blind (without seeing any model's score) by Claude Opus 5.5, not by a person. 72 of them (29%) turned out not to be real requirements (for example a sentence about the company), so they were excluded and 178 pairs remain in `data/gold_requirements.csv`. That 29% is itself a finding: the rule-based requirement splitter keeps many sentences that are not requirements. Because a model labeled the pairs, a 50-row sample for a human to check is in `data/gold_spotcheck.csv`; it is not filled in yet, so the agreement between the labels and a person (Cohen's kappa) is not measured.

**What it showed.** On the 178 pairs the evidence checker (DeBERTa-v3-large, requirement as written) scores ROC-AUC 0.834, accuracy 76%, precision 0.72, recall 0.74. About 17% of the pairs that only share wording with the requirement are wrongly called supported. Reading the requirement as a longer sentence ("The candidate has experience with: ...") was worse (accuracy 70%, 27% false support).

## Results

Current run (2026-12-05): all 1,759 test pairs (857 No Fit, 444 Potential Fit, 458 Good Fit), seed 0, with the final 8 GB model set (BGE-large, Qwen3 re-ranker, DeBERTa-v3-large NLI). The settings were tuned on training pairs only: requirement worded as written, evidence window of 1 (the line plus its neighbours), support threshold 0.4, partial threshold 0.05, coverage weight 0.8, label cut-offs 33.1 and 44.29 (saved in `src/ats_analyzer/config.json`; the first four were tuned in the main run, the coverage weight afterwards, see [Improvements after the main run](#improvements-after-the-main-run)).

| Pipeline tool, scored on its own | Accuracy | Order (Spearman) | Good above bad (ROC-AUC) | Overall (macro-F1) |
|---|---|---|---|---|
| Keyword match (spaCy) | 0.411 | 0.118 | 0.571 | 0.370 |
| Whole-text similarity (SBERT) | 0.407 | 0.189 | 0.608 | 0.361 |
| Per-requirement similarity (SBERT) | 0.399 | 0.089 | 0.541 | 0.341 |
| Re-ranker (cross-encoder) | 0.429 | 0.143 | 0.581 | 0.378 |
| Evidence checker (NLI) | 0.366 | 0.001 | 0.493 | 0.328 |
| **All combined (zero-shot pipeline)** | **0.383** | **0.084** | **0.539** | **0.361** |
| Baseline: random guessing | 0.397 | -0.013 | 0.485 | 0.301 |
| Baseline: always answer No Fit | 0.487 | - | 0.500 | 0.218 |

The trained classifier (ModernBERT-large NLI with LoRA) has the highest overall score, and the combined model built on it has the best ranking scores. All scored once on the same test pairs:

| Model | Accuracy | Order (Spearman) | Good above bad (ROC-AUC) | Overall (macro-F1) |
|---|---|---|---|---|
| **Trained classifier (ModernBERT-large NLI)** | **0.497** | 0.388 | 0.664 | **0.456** |
| Same classifier, wrong job given | 0.442 | 0.088 | 0.552 | 0.352 |
| Previous trained classifier (DeBERTa-v3-base) | 0.454 | 0.243 | 0.665 | 0.430 |
| Zero-shot pipeline, large models (this round) | 0.383 | 0.084 | 0.539 | 0.361 |
| Zero-shot pipeline, small MiniLM models (Experiment 1) | 0.427 | 0.142 | 0.592 | 0.387 |
| Pipeline with learned weights (large models) | 0.408 | 0.152 | 0.587 | 0.383 |
| **Combined model (ModernBERT + word-count models, `ensemble_modernbert`, picked on validation)** | 0.472 | **0.423** | **0.767** | 0.452 |
| Combined model, all inputs (+ pipeline scores; not the validation pick) | 0.476 | 0.444 | 0.785 | 0.447 |

In plain words:

- The trained classifier has the highest overall score (0.456) and clearly the best order score of any single model (0.388 vs 0.291 for the next best, the resume lookup; only the combined model below does better). But its overall lead over the word-count model that only reads the resume (0.441) is just 0.015, within test noise, and on good above bad it is slightly below that model (0.670) and the resume lookup (0.679). 99.9% of test resumes also appear in training, so models that memorise a resume's usual label do well; the reliable gain is ordering. With the wrong job it falls to 0.352, so it does read the job.
- **Best overall score vs best ranking.** ModernBERT's overall score (macro-F1 0.456) is the highest, but every top model (ModernBERT, the word-count models, the resume lookup, the combined model) is within test noise of the others, and the 95% interval on any of these scores is about ±0.06. Ranking quality is different: the combined model picked on validation (ROC-AUC 0.767, Spearman 0.423; 0.785 and 0.444 with the pipeline's scores added) is clearly above every single model, and its ROC-AUC gain over ModernBERT and over the word-count model is outside the noise (see [Improvements after the main run](#improvements-after-the-main-run)). Blending did not raise macro-F1 (about 0.45 for every combination).
- The zero-shot pipeline is only slightly better than guessing. Shown a Good Fit and a No Fit pair, it ranks the Good Fit higher 54% of the time (a coin flip is 50%).
- **The bigger pipeline models did not improve the overall fit score.** The small MiniLM pipeline scored 0.387 (ROC-AUC 0.592); the large-model pipeline scores 0.361 (0.539). The difference is within test noise, so call it a tie at best, not an improvement. Letting the pipeline learn its own weights (0.383) did not help either, and neither did tuning the formula's coverage weight (0.8, same 0.361).
- They did get better at the thing they are built for, checking one requirement at a time: hand-written pairs right went from 11 of 15 (MiniLM, 73%) to 13 of 15 (87%), and hand-written requirements from 62% to 87% right.
- The evidence checker alone is at chance on the dataset's labels (ROC-AUC 0.493), yet it is strong on single requirements (see below). Simple keyword matching and the re-ranker are the strongest single tools on the labels.
- Its accuracy (38%) is below always answering No Fit (49%), but that baseline never says Potential or Good Fit, so it is useless as a tool.

Hand-written resumes: pipeline 13 of 15 pairs right and 87% of the 90 requirements given the expected status (it was 62% with the small models); trained classifier 10 of 15 pairs (67%).

Hand-labeled requirement pairs (178): the evidence checker (DeBERTa-v3-large, requirement as written) gets ROC-AUC 0.834 on telling supported from not supported pairs (accuracy 76%). See [Hand-labeled requirement pairs](#hand-labeled-requirement-pairs).

Second dataset (ranking candidates per job; measured with the earlier small models): every tool scores 0.96 (NDCG@10), so it cannot tell them apart. Skill extraction against `job.csv`: precision 0.12, recall 0.22.

## Why the scores are low

Four findings, each from a recorded experiment:

1. **The answers mostly follow the resume, not the job.** 99.9% of test resumes also appear in the training data, but no test job does. Just giving each resume the answer it usually got in training, without reading the job at all, scores 0.42, better than our zero-shot pipeline (0.36 to 0.39).
2. **The answers are inconsistent.** In the training data, the same resume gets its usual answer only 57% of the time across different jobs, so no model can get close to 100%.
3. **Our pipeline measures something different from what the answers measure.** It checks whether the resume proves each requirement; the dataset's answers are broad overall judgments. Letting the pipeline learn its own weights barely helps (0.361 to 0.383 with the 8 GB models; 0.387 to 0.400 with the small models), and tuning how much requirement coverage counts in the score (any weight from 0.0 to 1.0) leaves the test score at 0.361, so the weight was not the problem: requirement coverage does not track these labels at any weight. A model has to be trained on the answers to do better.
4. **Checking requirements got better, but the labels did not follow.** With the large models, the pipeline gets 87% of hand-written requirements right (62% before), and the evidence checker separates supported from merely similar pairs well on the hand-labeled set (ROC-AUC 0.834). Yet on the dataset's labels that same checker is at chance (0.493), and the overall score did not rise (0.361 vs 0.387 with small models). So the dataset's fit labels seem to track overall similarity and other factors more than whether each requirement is proven. The trained classifier, which learns from those labels directly, is the only thing that clearly does better (0.456).

## Experiments

The experiments ran in three rounds. Experiments 1 and 2 are kept below as the history; **Experiment 3 has the final models and results** (see [Experiment 3](#experiment-3-the-8-gb-model-set-and-final-results)), including later [improvements](#improvements-after-the-main-run). Run any of them with `uv run ats experiment <name>`; each writes `results/experiments/<name>.json`, and the Experiments page shows them all, marked by round. Unless a row says otherwise, every number is on the 1,759 test pairs, and no test job ever appears in training.

### Experiment 1 vs Experiment 2

| Part | Experiment 1: small starting models | Experiment 2: stronger models |
|---|---|---|
| Goal | Get the whole pipeline working with small, fast models, and see whether training on the answers helps. | Experiment 1 scored low, so use the strongest models a 6 GB laptop GPU can run, and test several for each step. |
| Step 1: find skills | spaCy and our skill list | spaCy and our skill list, compared with two job-ad skill models |
| Step 2: find candidate lines | MiniLM (`all-MiniLM-L6-v2`, 22M parameters) | BGE-large (335M); also tried MiniLM, MPNet and mxbai-embed-large |
| Step 3: re-rank the lines | MiniLM re-ranker (22M) | BGE-reranker-v2-m3 (568M); also tried the MiniLM and mxbai re-rankers |
| Step 4: check the evidence | MiniLM NLI, then DeBERTa-v3-base NLI (184M) | DeBERTa-v3-large NLI (435M); also tried MiniLM and DeBERTa-v3-base NLI |
| Trained classifier | DeBERTa-v3-base, every weight trained, 85/15 train/practice split | DeBERTa-v3-large trained with LoRA, 80/20 split; also MiniLM, JobBERT and BGE-reranker |
| How it was tested | Each model run once on all test pairs and the 15 hand-written pairs. | One model swapped at a time on the same 400 test pairs and 15 hand-written pairs; the winners then run on all test pairs. |

### Experiment 1 results: small starting models

The small models were removed from the code once Experiment 2 began; their records are kept so the two rounds can be compared.

| Experiment | Overall (macro-F1) | Good above bad (ROC-AUC) | Overall with the wrong job |
|---|---|---|---|
| Our pipeline, untrained (MiniLM) | 0.387 | 0.592 | - |
| Shortcut: guess from the resume alone | 0.420 | 0.679 | 0.420 (ignores the job) |
| Word-count model, resume only | 0.441 | 0.670 | 0.441 (ignores the job) |
| Word-count model, resume and job | 0.436 | 0.647 | 0.392 |
| Our pipeline with learned weights (small MiniLM models) | 0.400 | 0.608 | - |
| Our pipeline with a bigger evidence checker (DeBERTa-v3-base NLI) | hand-written resumes only: requirement status right 67% (was 62%) | | |
| AI model trained on our data (DeBERTa-v3-base, every weight trained) | 0.430 | 0.665 | 0.341 |

What it showed: nothing beat the word-count model by more than the test set's noise (about 0.02 to 0.03), and the untrained pipeline was the weakest real model. That is why Experiment 2 replaced every model with a stronger one and tested alternatives for each step.

### Experiment 2 test plan: every model being tested

**Pipeline model swaps.** The current pipeline (BGE-large, BGE-reranker-v2-m3, DeBERTa-v3-large NLI) is the starting point. Each swap changes exactly one model and keeps the other two, then runs on the same 400 test pairs (label cut-offs tuned on the same 400 training pairs) and the 15 hand-written pairs. Because everything else is fixed, any change in score comes from the swapped model.

| Experiment | Step changed | Model tried | Size | Why it is in the test |
|---|---|---|---|---|
| `screen_large` | none | current models | | The starting point every swap is compared with |
| `screen_bi_minilm` | 2: find lines | `sentence-transformers/all-MiniLM-L6-v2` | 22M | Experiment 1's model: does a bigger finder help? |
| `screen_bi_mpnet` | 2: find lines | `sentence-transformers/all-mpnet-base-v2` | 110M | The strongest classic SBERT model |
| `screen_bi_mxbai` | 2: find lines | `mixedbread-ai/mxbai-embed-large-v1` | 335M | Another top large embedding model, same size as BGE-large |
| `screen_cross_minilm` | 3: re-rank | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22M | Experiment 1's model: does a bigger re-ranker help? |
| `screen_cross_mxbai` | 3: re-rank | `mixedbread-ai/mxbai-rerank-large-v1` | 435M | A large re-ranker built on DeBERTa-v3-large |
| `screen_nli_minilm` | 4: check evidence | `cross-encoder/nli-MiniLM2-L6-H768` | small | Experiment 1's model |
| `screen_nli_deberta_base` | 4: check evidence | `cross-encoder/nli-deberta-v3-base` | 184M | The mid-size checker that helped in Experiment 1 |

How the winner of each step is picked: a swap replaces the current model only if it beats it by more than 0.03 overall on the 400 pairs without getting fewer hand-written requirements right. A tie keeps the current model. The evidence checker stays DeBERTa-v3-large unless a swap clearly beats it. The winning set is then run on all 1,759 test pairs (`pipeline_large`) and its settings re-tuned with `uv run ats evaluate --tune`.

**Trained classifiers.** Each one learns from the same 80/20 split by job (5,022 training pairs, 1,219 practice pairs), keeps its best pass by practice score, and is scored once on all 1,759 test pairs, again with the wrong jobs, and on the 15 hand-written pairs.

| Experiment | Starting model | Size | What is trained | Why it is in the test |
|---|---|---|---|---|
| `finetune_minilm` | `cross-encoder/ms-marco-MiniLM-L6-v2` | 22M | Every weight (learning rate 0.00003, 16 pairs per update) | Does model size matter? |
| `finetune_jobbert` | `jjzha/jobbert-base-cased` | 110M | Every weight (learning rate 0.00002) | Pretrained on job ads: does knowing job-ad language help? |
| `finetune_deberta_large` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M | LoRA add-on layers, rank 16 (learning rate 0.0001) | The strongest model that fit 6 GB in Experiment 2's plan (the app now uses ModernBERT, see Experiment 3) |
| `finetune_bge_reranker` | `BAAI/bge-reranker-v2-m3` | 568M | LoRA add-on layers, rank 16 (learning rate 0.0001) | A search model of similar size: is an NLI start better? |

**Skill finding (`skill_extractors`).** Step 1's skill list is compared with two models trained to tag skills in job ads, `jjzha/jobbert_skill_extraction` and `jjzha/escoxlmr_skill_extraction`, on 300 job ads from the job-resume-matching dataset. A listed skill counts as found when it appears as a whole word inside a found phrase. Precision is the share of found phrases that contain a listed skill; recall is the share of listed skills found.

**Order (Experiment 2).** Everything shares one GPU, so the experiments run one after another: `finetune_deberta_large` first (about 45 minutes per pass), then the eight pipeline swaps, then `pipeline_large`, then `skill_extractors`, then the other three classifiers. The first try at `finetune_deberta_large` crashed at the end of its first pass: the downloaded model is stored in float16, the trained output layer stayed in float16, and the optimizer turned every weight into NaN on the first update. The model is now always loaded in float32. A second full run trained without errors but scored below Experiment 1 (0.408), and a check found its output layer started backwards: No Fit sat on the NLI model's entailment row. The layer is now reordered (see [How the classifier is fine-tuned](#how-the-classifier-is-fine-tuned)), and training was restarted again. Experiment 3 changed this plan.

### Experiment 2 results so far

The rows still marked pending below were not run as planned; Experiment 3 (8 GB GPU) re-ran the model swaps that mattered and replaced them.

| Experiment | Overall (macro-F1) | Good above bad (ROC-AUC) | Hand-written pairs right | Hand-written requirements right |
|---|---|---|---|---|
| Our pipeline, untrained (current models), hand-written only | - | - | 12 of 15 (was 11) | 79% (was 62%) |
| Our pipeline, untrained (current models), all test pairs (`pipeline_large`) | *pending* | | | |
| Pipeline model swaps (`screen_*`) | *pending* | | | |
| Largest AI model trained on our data (`finetune_deberta_large`) | 0.408 (Experiment 1's DeBERTa-v3-base: 0.430) | 0.571 (was 0.665) | 9 of 15 (was 8) | - |
| Other trained classifiers | *pending* | | | |
| Skill finding | *pending* | | | |

The hand-written result uses label cut-offs tuned for Experiment 1's models; the three misses are all Potential Fit resumes called Good Fit, which re-tuning the cut-offs should help. Its requirement status, which does not depend on the cut-offs, rose from 62% to 79%.

### Experiment 3: the 8 GB model set and final results

The third round moved to an RTX 5060 Ti with 8 GB (run under 140 W), which allowed the larger models used now. It first screened new models one swap at a time, then scored the winning set on every test pair, and trained the final classifier.

**Screening.** Each row changes one model and keeps the other two, on the same 400 test pairs (settings tuned on 500 training pairs) and the 15 hand-written pairs. The rule: a swap replaces the current model only if it wins the overall score (macro-F1) by more than 0.03 without doing worse on the hand-written requirements. The 178 hand-labeled pairs break ties. The baseline is BGE-large, BGE-reranker-v2-m3, and DeBERTa-v3-large NLI (`wanli`).

| Experiment | Model tried | Overall (macro-F1) | Good above bad (ROC-AUC) | Hand-written pairs right | Hand-written requirements right | Decision |
|---|---|---|---|---|---|---|
| `screen_bge_large` (baseline) | BGE-large + BGE-reranker + wanli NLI | 0.333 | 0.506 | 0.80 | 0.80 | starting point |
| `screen_bi_qwen3` | `Qwen/Qwen3-Embedding-0.6B` as step 2 | 0.324 | 0.515 | 0.667 | 0.778 | rejected: worse everywhere and slower (82 vs 51 minutes) |
| `screen_cross_qwen3` | `tomaarsen/Qwen3-Reranker-0.6B-seq-cls` as step 3 | 0.366 (+0.034) | 0.503 | 0.80 | 0.856 | adopted: wins by more than 0.03 and gets more requirements right |
| `screen_nli_zeroshot` | `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` as step 4 | 0.339 (+0.006) | 0.527 | 0.733 | 0.867 | rejected: gain is under the 0.03 bar |

Gold-set tiebreakers (178 hand-labeled pairs). The Qwen3 re-ranker separates supported from unsupported pairs better than the BGE one (ROC-AUC 0.708 vs 0.673, average precision 0.646 vs 0.598). The zero-shot NLI is worse than the one we kept at the same job (ROC-AUC 0.776 vs 0.834; on supported vs similar-wording pairs 0.789 vs 0.854).

**Final model set.** BGE-large (bi-encoder, kept), Qwen3-Reranker-0.6B (switched from BGE-reranker-v2-m3), DeBERTa-v3-large NLI `wanli` (kept), plus the ModernBERT-large NLI classifier fine-tuned with LoRA (rank 16, 2 passes, up to 2,048 tokens).

**Final results (all 1,759 test pairs).**

| Experiment | Overall (macro-F1) | Good above bad (ROC-AUC) | Order (Spearman) | Accuracy | Hand-written pairs right |
|---|---|---|---|---|---|
| Pipeline, small MiniLM models (`pipeline_minilm`, Experiment 1) | 0.387 | 0.592 | 0.142 | 0.427 | 0.733 |
| Pipeline, 8 GB model set (`pipeline_8gb`) | 0.361 | 0.539 | 0.084 | 0.383 | 0.867 |
| Pipeline with learned weights (`stacked_scores`) | 0.383 | 0.587 | 0.152 | 0.408 | - |
| Word-count model, resume only (`tfidf_resume`, never reads the job) | 0.441 | 0.670 | 0.290 | 0.449 | - |
| Word-count model, resume and job (`tfidf_both`) | 0.436 | 0.647 | 0.255 | 0.491 | - |
| Resume lookup shortcut (`resume_lookup`, never reads the job) | 0.420 | 0.679 | 0.291 | 0.504 | - |
| DeBERTa-v3-base trained (`finetune_deberta`, Experiment 1) | 0.430 | 0.665 | 0.243 | 0.454 | 0.533 |
| **ModernBERT-large NLI trained (`finetune_modernbert_nli`)** | **0.456** | 0.664 | 0.388 | 0.497 | 0.667 |
| Combined model (`ensemble_modernbert`, ModernBERT + word-count models, picked on validation; added after the main run) | 0.452 | **0.767** | **0.423** | 0.472 | - |
| Combined model, all inputs (+ pipeline scores; not the validation pick) | 0.447 | 0.785 | 0.444 | 0.476 | - |

What it showed:

- **ModernBERT has the highest overall score and clearly the best order score, but the overall lead is small.** It beats DeBERTa-v3-base (0.430) by 0.026 and the word-count model that only reads the resume (0.441) by just 0.015, both within the test set's noise (about 0.02 to 0.03). On good above bad it is slightly below that word-count model (0.664 vs 0.670) and the resume lookup (0.679). The order score is the clear gain (0.388 vs 0.291 for the best baseline). Reason: 99.9% of test resumes also appear in training, so models that memorise a resume's usual label do well even without reading the job; the reliable gain is ordering.
- **It reads the job.** With the wrong job its overall score drops from 0.456 to 0.352.
- **Training:** 5,022 training and 1,219 validation pairs; 7.2M of its 403M parameters were trained. Validation overall score was 0.418 after pass 1 and 0.422 after pass 2, so pass 2 was kept.
- **Bigger pipeline models checked requirements better but did not match the labels better.** Hand-written pairs went from 73% to 87% and the evidence checker is strong on the hand-labeled set, but the overall score on the dataset is 0.361 against 0.387 for MiniLM, within noise of each other. See [Why the scores are low](#why-the-scores-are-low).
- **Learning weights over the pipeline's scores** gave 0.383, no better than the small models alone.

Speed and memory on the 8 GB card: scoring uses batches of 16 (batches of 64 spilled into shared system memory and ran about 6 times slower); the classifier trains with length-grouped batches of at most 3,072 padded tokens, about 23 minutes per pass; the full pipeline evaluation takes about 75 minutes.

### Improvements after the main run

Three additions were made after the results above, plus a measure of how much to trust any of the scores. All numbers are on the same 1,759 test pairs.

**1. The pipeline's formula weight is now tuned.** The score formula's coverage weight (how much requirement coverage counts against keyword overlap) used to be fixed at 0.7. It is now tuned on the 1,000 training pairs over 0.0 to 1.0, after the existing grid (evidence wording, thresholds, label cut-offs). Tuning chose 0.8 (so the score is `100 * (0.8 * coverage + 0.2 * keyword overlap)`) with label cut-offs 33.1 and 44.29, now saved in `src/ats_analyzer/config.json`. On the test pairs the combined score did not change: overall (macro-F1) 0.361, good above bad (ROC-AUC) 0.539, order (Spearman) 0.084. So the weight was not the problem: requirement coverage does not track these labels at any weight.

**2. A combined model (`ensemble_modernbert`).** A logistic regression (a simple model that learns how much to trust each input) is fitted only on ModernBERT's 1,219 validation pairs. That is fair because neither ModernBERT nor the other inputs learned from those pairs: the word-count models (TF-IDF) and the resume lookup are refit on the 5,022 training pairs only. Its inputs are ModernBERT's three probabilities, the two word-count models' probabilities, the lookup's probabilities, and the pipeline's scores. It is then scored on the 1,759 test pairs. Several input sets were compared:

| Inputs | Overall (macro-F1) | Good above bad (ROC-AUC) | Order (Spearman) |
|---|---|---|---|
| ModernBERT alone (its most likely answer, "argmax") | 0.456 | 0.664 | 0.388 |
| ModernBERT, recalibrated | 0.448 | 0.761 | 0.396 |
| ModernBERT + TF-IDF (chosen on validation) | 0.452 | 0.767 | 0.423 |
| ModernBERT + TF-IDF + resume lookup | 0.451 | 0.768 | 0.423 |
| All of those + the pipeline's scores | 0.447 | **0.785** | **0.444** |
| Everything except ModernBERT | 0.441 | 0.714 | 0.343 |

- **Recalibrating ModernBERT alone lifts good above bad from 0.664 to 0.761.** "Recalibrated" means the combiner uses all three of ModernBERT's probabilities instead of only P(Good Fit), so a pair that looks like Potential Fit is no longer mixed in with the rest.
- **Adding TF-IDF and the pipeline's scores raises good above bad to 0.785 and order to 0.444, the best in the project** (though this set was not the one picked on validation). Both are clearly above every single model (the best single-model values are 0.679 and 0.388).
- **The overall score (macro-F1) does not improve.** Every combination is about 0.45, no better than ModernBERT alone (0.456).
- **ModernBERT matters.** Dropping it costs about 0.07 good above bad (0.785 to 0.714) and about 0.10 order (0.444 to 0.343).
- **The "best" set was picked on validation, not test.** The set with the best cross-validated overall score on the validation pairs is ModernBERT + TF-IDF (0.451), so that is the one reported as the combined model's headline result (0.452 / 0.767 / 0.423). The larger set with the pipeline's scores scores higher on test ranking but was not chosen by that rule, so treat its 0.785 and 0.444 as the best seen, not as a pre-registered result.

**3. Tuned label cut-offs for ModernBERT.** Instead of taking the highest probability as the answer, cut-offs on an expected score can be chosen on the validation pairs. They did not help on test: ModernBERT's macro-F1 is 0.447 with tuned cut-offs against 0.456 with argmax, and the best combined set 0.453 against 0.452 (a tie). The ranking scores cannot change, since cut-offs only move the label boundaries.

**4. Confidence intervals (`uv run ats bootstrap`).** A score from 1,759 pairs is a measurement with noise, so each score has a 95% interval from a cluster bootstrap: 2,000 resamples where whole jobs are drawn with replacement, because many pairs share one job and are not independent. In each resample every model is rescored; the middle 95% of those scores is the interval. For two models, the same resamples give a paired difference (a minus b) and the share of resamples where a is better. A difference whose interval does not include 0 is outside the noise.

| Model | Overall (macro-F1) | Good above bad (ROC-AUC) | Order (Spearman) |
|---|---|---|---|
| ModernBERT | 0.456 (0.382 to 0.520) | 0.664 (0.560 to 0.762) | 0.388 (0.293 to 0.483) |
| Combined, ModernBERT + TF-IDF (best set) | 0.452 (0.384 to 0.518) | 0.767 (0.702 to 0.828) | 0.423 (0.323 to 0.524) |
| Combined, all inputs (`ensemble_all`) | 0.447 (0.387 to 0.507) | 0.785 (0.729 to 0.842) | 0.444 (0.357 to 0.532) |
| Word-count model, resume only (`tfidf_resume`) | 0.440 (0.384 to 0.492) | 0.670 (0.597 to 0.740) | 0.290 (0.160 to 0.405) |
| Resume lookup shortcut (`resume_lookup`) | 0.420 (0.372 to 0.464) | 0.679 (0.604 to 0.749) | 0.291 (0.170 to 0.401) |
| Pipeline, combined score (`pipeline_combined`) | 0.361 (0.316 to 0.408) | 0.539 (0.463 to 0.619) | 0.084 (-0.005 to 0.190) |
| Pipeline, re-ranker step (`pipeline_cross_requirements`) | 0.378 (0.341 to 0.416) | 0.581 (0.515 to 0.656) | 0.143 (0.054 to 0.246) |

Paired differences (a minus b; the last column is the share of the 2,000 resamples in which a was better; an interval that excludes 0 is marked with an asterisk):

| a minus b | Metric | Difference | 95% interval | a better in |
|---|---|---|---|---|
| ModernBERT − TF-IDF resume only | macro-F1 | +0.015 | -0.072 to 0.100 | 60% |
| | ROC-AUC | -0.006 | -0.105 to 0.094 | 44% |
| | Spearman | +0.098 | -0.024 to 0.212 | 95% |
| ModernBERT − resume lookup | macro-F1 | +0.036 | -0.052 to 0.116 | 78% |
| | ROC-AUC | -0.015 | -0.115 to 0.085 | 35% |
| | Spearman | +0.097 | -0.025 to 0.211 | 95% |
| Combined (best set) − ModernBERT | macro-F1 | -0.004 | -0.073 to 0.077 | 47% |
| | ROC-AUC | +0.103 * | 0.023 to 0.193 | 99% |
| | Spearman | +0.035 | -0.001 to 0.071 | 97% |
| Combined (best set) − TF-IDF resume only | macro-F1 | +0.011 | -0.043 to 0.068 | 65% |
| | ROC-AUC | +0.097 * | 0.022 to 0.174 | 99% |
| | Spearman | +0.133 * | 0.034 to 0.239 | 100% |
| ModernBERT with tuned cut-offs − ModernBERT | macro-F1 | -0.009 | -0.063 to 0.054 | 40% |
| Pipeline combined − pipeline re-ranker step | macro-F1 | -0.017 | -0.052 to 0.022 | 20% |
| | ROC-AUC | -0.042 | -0.097 to 0.004 | 4% |
| | Spearman | -0.059 | -0.130 to 0.004 | 4% |
| Pipeline combined − pipeline keyword overlap | macro-F1 | -0.009 | -0.056 to 0.035 | 35% |
| | ROC-AUC | -0.031 | -0.113 to 0.045 | 21% |
| | Spearman | -0.033 | -0.124 to 0.062 | 25% |

In plain words:

- **The intervals are wide, about ±0.06 on the overall score.** Differences smaller than that are not settled by this test set.
- **ModernBERT vs the word-count model that only reads the resume: no interval excludes zero.** The order score leans ModernBERT (better in 95% of resamples), but that is not conclusive. The same holds against the resume lookup.
- **The combined model beats both ModernBERT and the word-count model on good above bad, with intervals that exclude zero**, and beats the word-count model on order too. Against ModernBERT its order gain is borderline (the interval just reaches zero). It does not beat either on overall score.
- **The pipeline's combined score is worse than its own re-ranker step** on good above bad and on order in about 96% of resamples. The formula that mixes its signals does not help, which matches the coverage-weight result above. The intervals only just include zero, so this is strong leaning evidence, not proof.
- Tuned cut-offs leave the ranking scores unchanged (a difference of exactly 0), so only the overall score is compared.

### How each experiment works

**Our pipeline, untrained (`uv run ats evaluate --tune`, or `pipeline_large` to record it as an experiment).** The reference point.
1. Run steps 1 to 4 of the pipeline on 1,000 training pairs. Model outputs are cached under `results/cache/<model tag>/`, where the tag changes whenever any of the three models changes, so a model swap never reuses old outputs.
2. Try every combination of evidence wording (requirement as written or as "The candidate has experience with: ..."), entailment threshold (0.3 to 0.7), and partial threshold (0.1 to 0.5). For each, pick the two label cut-offs that give the best overall score.
3. Save the best combination, then score all 1,759 test pairs once with it.
4. Question it answers: how well does checking evidence requirement by requirement match the dataset's answers?

**Shortcut: guess from the resume alone (`resume_lookup`).** A test of the dataset, not a real model.
1. For each resume in the training data, count how often it was labeled No, Potential, and Good Fit across all its jobs.
2. For each test pair, look up that resume and use those counts as the prediction. The job is never read.
3. Question it answers: how much do the answers depend on the resume instead of the job? Answer: a lot. It scores 0.42, better than our pipeline, because 99.9% of test resumes also appear in training.

**Word-count model, resume only (`tfidf_resume`).**
1. Turn each training resume into word and two-word-phrase counts (TF-IDF, the 30,000 most useful terms), weighting rare words more.
2. Train a logistic regression to predict the label from those counts. Each label is weighted equally so it cannot just predict No Fit.
3. Score the test pairs. The job is never read.
4. Question it answers: can a simple model that never sees the job beat our pipeline? Yes (0.441).

**Word-count model, resume and job (`tfidf_both`).**
1. Same as above, but the job description gets its own word counts, and the model sees both side by side.
2. Question it answers: does adding the job help a simple model? Barely (0.436). But it does use the job: with the wrong job it drops to 0.392.

**Our pipeline with learned weights (`stacked_scores`).**
1. Run the pipeline on 1,000 training pairs and save every number it produces: the five tool scores, the share of covered, partial, and missing requirements, the number of requirements, and the length of each text.
2. Train a logistic regression on those numbers instead of using the fixed coverage / keyword-overlap formula.
3. Question it answers: is the formula the problem, or the signals? The signals: it only reaches 0.383 with the 8 GB models (ROC-AUC 0.587; it was 0.400 with the small MiniLM models).

**Largest AI model trained on our data (`finetune_deberta_large`).**
1. Start from DeBERTa-v3-large already trained on NLI, and fine-tune it with LoRA exactly as described in [How the classifier is fine-tuned](#how-the-classifier-is-fine-tuned): 80/20 train/validation split by job, 3 passes, best pass kept by validation macro-F1.
2. Score the test pairs once with the kept version, then again with the wrong jobs, then the 15 hand-written pairs.
3. Question it answers: does the strongest model that fits this machine beat the earlier DeBERTa-v3-base (0.430) and the word-count model (0.436) by more than the test set's noise (about 0.02 to 0.03)?
4. Result: no. Validation macro-F1 by pass was 0.242, 0.326, 0.334, so pass 3 was kept. On test it scored 0.408, with ROC-AUC 0.571, both below Experiment 1's smaller model (0.430 and 0.665). With the wrong job it fell to 0.346, a drop of 0.06, so it does read the job. Training loss kept falling (1.51 to 0.76) while validation barely moved, so the extra size mostly memorised the training jobs instead of learning what makes a resume fit a new job. Training LoRA add-on layers only, instead of every weight, may also limit it.

**Experiment 1: DeBERTa-v3-base, full fine-tune (`finetune_deberta`, model since removed).**
1. Started from `cross-encoder/nli-deberta-v3-base` (184M parameters) and updated every weight, with 15% of training jobs held back for validation, learning rate 0.00002, 3 passes.
2. Validation macro-F1 by pass: 0.304, 0.415, 0.394, so pass 2 was kept.
3. Result: 0.430 on test, beating the earlier pipeline (0.387) and tying the word-count model. With the wrong job it fell to 0.341, the biggest drop of any model, so it does read the job.

**Experiment 1: bigger evidence checker (`nli_deberta`).**
1. Replaced the MiniLM NLI model in step 4 with `cross-encoder/nli-deberta-v3-base`, nothing else changed, and ran the 15 hand-written pairs.
2. Requirement status right went from 62% to 67%; pairs right stayed at 11 of 15. This is what led to using a large DeBERTa NLI model in step 4.

### The checks used on every experiment

- **Wrong-job test.** Each test resume is given a different, random test job, keeping the original answer. A model that reads the job should drop toward random guessing; one that does not change is only remembering resumes.
- **Hand-written resumes.** 15 pairs in `samples/synthetic/` with known answers, used only for checking, never for tuning.
- **One final test.** Settings and the best training pass are chosen on training data only, and the test pairs are scored once.

### What Experiment 1's DeBERTa-v3-base model showed

- **It learned something real about fit:** its practice score rose from 0.304 to 0.415 on jobs it never saw.
- **It ties the word-count model:** 0.430 vs 0.436 overall, 0.665 vs 0.647 good above bad, 0.454 vs 0.491 accuracy.
- **It reads the job:** the wrong job drops it to 0.341, close to random guessing.
- **It leans toward No Fit on short, clean resumes:** 8 of 15 hand-written pairs right (all 5 no-fit, 3 of 5 good, 0 of 5 potential), fewer than the pipeline's 11. In 4 of 5 jobs it still gives the good resume the highest Good Fit chance, so its ordering is mostly right even when its answer is off.

## How the app was tested

| Check | What it covers | Command |
|---|---|---|
| Python unit tests | Text parsing, scoring, the training loop (including resuming after a crash), experiment records, the web API | `uv run pytest` |
| Frontend unit tests | Each page renders the right numbers and wording from sample API data | `npm test` in `web/` |
| Browser tests, mocked | All three pages in a real browser (Playwright) with fixed API answers, including phone width | `npm run e2e` in `web/` |
| Browser tests, live | The real server and models: analyze a sample resume, upload a file, load results | see Usage |
| Wrong-job test | The trained model is not just remembering resumes | `uv run ats experiment finetune_deberta --skip-training` |
| Hand-written resumes | 15 pairs with known answers you can read yourself | `uv run ats evaluate` |

## Limitations

- Requirement splitting and skill matching are rule-based and miss some formats; the skill dictionary contains noise.
- PDF text extraction can scramble multi-column resumes; the UI lets you fix the text before analysis.
- The primary labels are document-level and coarse.
- Hiring tools can encode bias. This project does not audit for it.
