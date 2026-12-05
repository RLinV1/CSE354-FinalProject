# Resume ATS Analyzer

CSE354 NLP project. Given a resume and a job description, it shows which job requirements the resume actually supports, which are only similar in wording, and which are missing, and gives an overall compatibility score. It also measures how much each NLP model adds.

It gives two answers side by side:

1. **A requirement-by-requirement check (our pipeline).** It splits the job into requirements and looks for a resume line that proves each one. It uses its AI models as released, without training them on this task ("zero-shot"); only a few settings (two cut-off scores, two confidence thresholds, and how the requirement is worded for the evidence checker) are chosen using training data. This is what explains *why* a resume fits or not.
2. **A trained AI model (DeBERTa-v3-large).** It reads the whole resume and job at once and predicts No Fit, Potential Fit, or Good Fit, with how sure it is of each. It was trained on labeled examples because the pipeline alone scored only a little better than guessing.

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
        RR["Step 3 · Re-ranker (BGE-reranker-v2-m3)<br/>read requirement + line together,<br/>put the most relevant line first"]
        NLI{"Step 4 · NLI (DeBERTa-v3-large)<br/>does one of the 5 lines<br/>prove the requirement?"}
        COV(["covered"])
        PAR(["partial"])
        MIS(["missing"])
        CS["Coverage<br/>(covered + ½ × partial) ÷ requirements"]
        KW["Keyword overlap<br/>job skills found in the resume ÷ job skills"]
        SC["Step 5 · Score<br/>100 × (0.7 × coverage + 0.3 × overlap)"]
        LB(["Below 21.26: No Fit<br/>21.26 to 28.83: Potential Fit<br/>28.83 and up: Good Fit"])
    end

    subgraph B["Path B: trained classifier"]
        DB["DeBERTa-v3-large, fine-tuned on this dataset<br/>reads job + resume together<br/>(first 512 tokens)"]
        PR(["Chance of No Fit / Potential Fit / Good Fit"])
    end

    OUT[["Analyze page<br/>score and label, requirement table with evidence,<br/>missing qualifications, DeBERTa prediction"]]

    JD --> REQ
    RS --> LIN
    REQ --> RET
    LIN --> RET
    RET --> RR --> NLI
    NLI -->|"yes, 50%+ sure"| COV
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
| 2. Find candidate lines | Sentence embeddings (SBERT-style bi-encoder) | `BAAI/bge-large-en-v1.5` | 335M parameters |
| 3. Re-rank them | Cross-encoder re-ranker | `BAAI/bge-reranker-v2-m3` | 568M |
| 4. Check the evidence | NLI (natural language inference) | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M |
| 5. Score | Fixed formula | none | - |
| Separate | Trained fit classifier | the same DeBERTa-v3-large NLI model, fine-tuned here with LoRA (see [How the classifier is fine-tuned](#how-the-classifier-is-fine-tuned)) | 435M |

Steps 1 to 5 are the "zero-shot" pipeline: its models are used as downloaded and never trained on this dataset. Each is the strongest openly available model for its job that runs on a 6 GB laptop GPU; together they use about 3 GB in half precision, and one analysis takes a few seconds. The DeBERTa classifier is the only model trained in this project, and it runs next to the pipeline instead of replacing a step.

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
1. For each of the 5 lines, the NLI model reads the line as a premise and the requirement as a claim, and gives three probabilities: **entails** (the line proves it), **contradicts**, or **neutral** (related but not proof).
2. If any line entails the requirement with probability 0.5 or more, the requirement is **covered**, and that line is shown as the evidence.
3. If not, it is **partial** when the best re-ranker score is 0.3 or more or the requirement's skill appears anywhere in the resume, and **missing** otherwise.

**Step 5. Score and label.**
1. Requirement coverage = (covered + half of partial) / number of requirements.
2. Keyword overlap = share of the job's skills that also appear in the resume.
3. Score = `100 * (0.7 * coverage + 0.3 * keyword overlap)`.
4. Score below 21.26 is **No Fit**, 21.26 to 28.83 is **Potential Fit**, 28.83 or more is **Good Fit**. These two cut-offs, plus the 0.5 and 0.3 thresholds, were picked by trying combinations on 1,000 training pairs and keeping the one with the best overall score (macro-F1). They are in `src/ats_analyzer/config.json` and are re-chosen the same way whenever the models change (`uv run ats evaluate --tune`).
5. The missing-qualifications list is every missing requirement plus every job skill not found in the resume.

**Separately: the trained classifier (DeBERTa-v3-large).**
1. The job and the resume are joined into one input. If together they are longer than 512 tokens (about 380 words), the longer one is cut down first.
2. The model reads both at once and outputs three probabilities that add up to 100%: No Fit, Potential Fit, Good Fit.
3. The highest one is its answer. The app shows it next to the pipeline's score.

### How the classifier is fine-tuned

Fine-tuning means taking a model that already understands English and teaching it one new task with labeled examples. Here the task is: given a job and a resume, answer No Fit, Potential Fit, or Good Fit.

**The starting model.** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (435M parameters). DeBERTa-v3-large is one of the strongest English models of its size for classification. This version was already trained on five NLI datasets (MNLI, FEVER, ANLI, LingNLI, WANLI) to decide whether one text proves, contradicts, or is unrelated to another. That is close to our task, so it starts with a useful skill. Its 3-way NLI output layer is reused as our 3-way fit output.

**The data.** The 5,022 training pairs and 1,219 validation pairs from [How the data is split](#how-the-data-is-split). The 1,759 test pairs are never seen during training.

**Each training example.**
1. The job and the resume are joined into one input: `[CLS] job [SEP] resume [SEP]`.
2. The input is cut to 512 tokens. Every pair is longer (the median is about 1,470 tokens), so the longer text is trimmed first, and the model usually sees roughly the first 250 tokens of each.
3. The model outputs three numbers, turned into three probabilities, and is told the correct label.

**LoRA: how a 435M model trains on a 6 GB GPU.** Normal fine-tuning updates every weight and needs about 7 GB just for the weights, their gradients, and the optimizer's memory. LoRA (low-rank adaptation) freezes the original weights and adds small trainable matrices (rank 16) next to every linear layer; only those and the output layer are trained. That cuts the trainable part to a few percent of the model and peak GPU memory to about 3.5 GB. At the end the small matrices are merged back into the model, so the saved model is a normal DeBERTa-v3-large with no extra parts.

**Training settings.**

| Setting | Value | Why |
|---|---|---|
| Passes over the data (epochs) | 3 | The best pass is kept, so extra passes cannot make the saved model worse |
| Pairs per update | 16 (4 at a time, 4 steps of gradient accumulation) | Fits in memory while keeping updates stable |
| Learning rate | 0.0001, warmed up over the first 10% of updates, then lowered linearly to 0 | LoRA layers start at zero and need a larger rate than full fine-tuning |
| Optimizer | AdamW, weight decay 0.01, gradients clipped at 1.0 | Standard for transformer fine-tuning |
| Stored weights | The model is loaded in float32, even though the downloaded copy is stored in float16 | In float16, Adam's running averages underflow to zero and then divide by zero; in the first full run this turned every weight into NaN on the first update. A later run that only made the trained part float32 still scored low, so now the whole model is float32, as this recipe intends |
| Output layer | Starts from the NLI model's own output layer, reordered so Good Fit begins as entailment, Potential Fit as neutral and No Fit as contradiction | The downloaded order is entailment, neutral, contradiction, which put No Fit on the entailment row: before training that scored ROC-AUC 0.40 on 400 practice pairs (backwards), against 0.52 after reordering |
| Bad updates | An update whose gradient is not a finite number is skipped and counted (`skipped_steps` in the record); the log shows the average loss and the skip count at every checkpoint | A safety net, so one bad batch cannot ruin the weights, and a visible warning if many updates go wrong |
| Loss | Cross-entropy, weighted by label so each label counts equally | About half the pairs are No Fit; without weights the model learns to say No Fit |
| Precision | bfloat16 for the math, float32 for the stored weights | About twice as fast with the same results |
| Memory saving | Activation checkpointing (recompute instead of store) | Needed to fit 512 tokens on 6 GB |
| LoRA | rank 16, alpha 32, dropout 0.1, on all linear layers | Common settings that work well for classification |
| Seed | 0 | Same split and same order every run |

**Choosing the final model.**
1. After each pass, the model scores the 1,219 validation pairs.
2. The pass with the best validation macro-F1 is merged and saved; a later pass replaces it only if it does better.
3. After the last pass, that saved model scores the 1,759 test pairs once, then the same pairs with wrong jobs, then the 15 hand-written pairs. All of it goes into `results/experiments/finetune_deberta_large.json` with the per-pass history.

**Interruptions.** Every 40 updates (about 17 minutes) the trainable weights, optimizer, learning-rate schedule, and history are saved. Running `uv run ats train` again with the same settings continues from that point.

## Setup

Needs [uv](https://docs.astral.sh/uv/). The project pins Python 3.12 and the CUDA 12.6 build of PyTorch; it also runs on CPU, only slower.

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

Train the fit classifier (needs a CUDA GPU; about 45 minutes per pass and 2 hours 50 minutes in total, scoring included, on a laptop RTX 3060 with 6 GB). It saves a resumable checkpoint every 40 updates (about every 5 to 7 minutes), so if it is interrupted, run the same command again and it continues where it stopped. The model is saved to `%LOCALAPPDATA%\cse354\fit-classifier-large` (override with `ATS_MODEL_DIR`), and the record goes to `results/experiments/finetune_deberta_large.json`:

```powershell
uv run ats train
```

Run one named experiment (`resume_lookup`, `tfidf_resume`, `tfidf_both`, `stacked_scores`, `pipeline_large`, `finetune_deberta_large`):

```powershell
uv run ats experiment tfidf_both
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

No public dataset labels individual requirements, so the claim that NLI separates real evidence from similar wording needs a small hand-labeled set. `ats evaluate` writes `data/gold_requirements_to_label.csv` with requirement and evidence pairs. Fill in `label` (`supported` or `not supported`) and `vocab_only` (`True` when the pair shares words but the evidence does not prove the requirement), save it as `data/gold_requirements.csv`, and rerun `ats evaluate`. The results then include a `gold.csv` table.

## Results

Full run on 2026-12-01 with the earlier small models (MiniLM pipeline; the current large models are scored after the training run finishes): all 1,759 test pairs (857 No Fit, 444 Potential Fit, 458 Good Fit), seed 0, cut-offs set on 1,000 training pairs.

| Pipeline tool, scored on its own | Accuracy | Order (Spearman) | Good above bad (ROC-AUC) | Overall (macro-F1) |
|---|---|---|---|---|
| Keyword match (spaCy) | 0.409 | 0.131 | 0.579 | 0.361 |
| Whole-text similarity (SBERT) | 0.402 | 0.108 | 0.555 | 0.341 |
| Per-requirement similarity (SBERT) | 0.397 | 0.072 | 0.535 | 0.344 |
| Re-ranker (cross-encoder) | 0.380 | 0.073 | 0.541 | 0.355 |
| Evidence checker (NLI) | 0.405 | 0.040 | 0.531 | 0.333 |
| **All combined (final pipeline)** | **0.427** | **0.142** | **0.592** | **0.387** |
| Baseline: random guessing | 0.397 | -0.013 | 0.485 | 0.301 |
| Baseline: always answer No Fit | 0.487 | - | 0.500 | 0.218 |

In plain words:

- Combining the tools beats every tool on its own.
- It is better than guessing, but not by much. Shown a Good Fit and a No Fit pair, it ranks the Good Fit higher 59% of the time (a coin flip is 50%).
- Its accuracy (43%) is below always answering No Fit (49%), but that baseline never says Potential or Good Fit, so it is useless as a tool.
- Potential Fit is the hardest answer: only 21% of those pairs are caught (No Fit 54%, Good Fit 42%).
- Simple keyword matching is the strongest single tool. The AI models, used without training, add little on this dataset.
- Giving the evidence checker the requirement exactly as written works better than rewording it into a sentence (0.387 vs 0.372).

Hand-written resumes: 11 of 15 pairs right (every good and no-fit pair, 1 of 5 potential). 62% of the 90 requirements get the expected status. The main mistake: the evidence checker marks 20 requirements `partial` that the resume clearly proves, so the pipeline under-counts what a resume covers.

Second dataset (ranking candidates per job): every tool scores 0.96 (NDCG@10), so it cannot tell them apart. Skill extraction against `job.csv`: precision 0.12, recall 0.22.

## Why the scores are low

Three findings, each from a recorded experiment:

1. **The answers mostly follow the resume, not the job.** 99.9% of test resumes also appear in the training data, but no test job does. Just giving each resume the answer it usually got in training, without reading the job at all, scores 0.42, better than our pipeline's 0.39.
2. **The answers are inconsistent.** In the training data, the same resume gets its usual answer only 57% of the time across different jobs, so no model can get close to 100%.
3. **Our pipeline measures something different from what the answers measure.** It checks whether the resume proves each requirement; the dataset's answers are broad overall judgments. Letting the pipeline learn its own weights barely helps (0.40). A model has to be trained on the answers to do better.

## Experiments

The experiments ran in two rounds. Run any of them with `uv run ats experiment <name>`; each writes `results/experiments/<name>.json`, and the Experiments page shows them all, marked Experiment 1 or Experiment 2. Unless a row says otherwise, every number is on the 1,759 test pairs, and no test job ever appears in training.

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
| Our pipeline with learned weights | 0.400 | 0.608 | - |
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
| `finetune_deberta_large` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | 435M | LoRA add-on layers, rank 16 (learning rate 0.0001) | The strongest model that fits 6 GB; the app's classifier |
| `finetune_bge_reranker` | `BAAI/bge-reranker-v2-m3` | 568M | LoRA add-on layers, rank 16 (learning rate 0.0001) | A search model of similar size: is an NLI start better? |

**Skill finding (`skill_extractors`).** Step 1's skill list is compared with two models trained to tag skills in job ads, `jjzha/jobbert_skill_extraction` and `jjzha/escoxlmr_skill_extraction`, on 300 job ads from the job-resume-matching dataset. A listed skill counts as found when it appears as a whole word inside a found phrase. Precision is the share of found phrases that contain a listed skill; recall is the share of listed skills found.

**Order.** Everything shares one GPU, so the experiments run one after another: `finetune_deberta_large` first (about 45 minutes per pass), then the eight pipeline swaps, then `pipeline_large`, then `skill_extractors`, then the other three classifiers. The first try at `finetune_deberta_large` crashed at the end of its first pass: the downloaded model is stored in float16, the trained output layer stayed in float16, and the optimizer turned every weight into NaN on the first update. The model is now always loaded in float32. A second full run trained without errors but scored below Experiment 1 (0.408), and a check found its output layer started backwards: No Fit sat on the NLI model's entailment row. The layer is now reordered (see [How the classifier is fine-tuned](#how-the-classifier-is-fine-tuned)), and training was restarted again.

### Experiment 2 results so far

| Experiment | Overall (macro-F1) | Good above bad (ROC-AUC) | Hand-written pairs right | Hand-written requirements right |
|---|---|---|---|---|
| Our pipeline, untrained (current models), hand-written only | - | - | 12 of 15 (was 11) | 79% (was 62%) |
| Our pipeline, untrained (current models), all test pairs (`pipeline_large`) | *pending* | | | |
| Pipeline model swaps (`screen_*`) | *pending* | | | |
| Largest AI model trained on our data (`finetune_deberta_large`) | 0.408 (Experiment 1's DeBERTa-v3-base: 0.430) | 0.571 (was 0.665) | 9 of 15 (was 8) | - |
| Other trained classifiers | *pending* | | | |
| Skill finding | *pending* | | | |

The hand-written result uses label cut-offs tuned for Experiment 1's models; the three misses are all Potential Fit resumes called Good Fit, which re-tuning the cut-offs should help. Its requirement status, which does not depend on the cut-offs, rose from 62% to 79%.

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
2. Train a logistic regression on those numbers instead of using the fixed 0.7 / 0.3 formula.
3. Question it answers: is the formula the problem, or the signals? The signals: it only reaches 0.400.

**Largest AI model trained on our data (`finetune_deberta_large`, also `uv run ats train`).**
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
