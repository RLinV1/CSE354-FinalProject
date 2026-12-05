# Resume ATS Analyzer

CSE354 NLP project. Give it a resume and a job description. It shows which job requirements the resume proves, which it only comes close to, and which are missing, and it gives an overall fit label: No Fit, Potential Fit or Good Fit. It also records how well every model we tried did, across two rounds of experiments.

This is a course project. Its scores are not a basis for real hiring decisions.

## How the app works

The app gives two answers side by side:

1. **A step-by-step checker (our pipeline).** It splits the job into requirements and looks for a resume line that proves each one, like a recruiter ticking boxes. Its models are used as downloaded, never trained on our labels; only a few cut-offs are tuned. Because it points at the lines it used, it can explain *why* a resume fits.
2. **A trained model (the classifier).** One language model that we trained on our labeled pairs. It reads the whole job and resume at once and picks a label, with how sure it is of each. It cannot point at evidence.

```mermaid
flowchart TB
    JD[/"Job description"/] --> REQ["1 · Split the job into requirements and find skill words"]
    RS[/"Resume"/] --> LIN["1 · Split the resume into lines and find skill words"]
    REQ --> RET["2 · Find the 5 resume lines closest in meaning to each requirement"]
    LIN --> RET
    RET --> RR["3 · Re-rank those lines, most relevant first"]
    RR --> NLI{"4 · Does a line prove the requirement?"}
    NLI -->|yes| COV(["covered"])
    NLI -->|close line or same skill| PAR(["partial"])
    NLI -->|no| MIS(["missing"])
    COV & PAR & MIS --> SC["5 · Score out of 100: 70% requirements covered + 30% skills shared → label"]
    JD & RS --> CLF["Trained model: reads both together"]
    SC & CLF --> OUT[["Analyze page: score, label, a card per requirement, missing skills, trained model's label"]]
```

**Pages.**
- **Analyze:** paste or upload a resume and a job, or pick one from the sample library (15 resumes and 5 jobs we wrote, for trying the app; they are not used to test any model), then see the score, a card for every requirement with the line that proves it, the missing skills, and the trained model's label.
- **Results:** how the checker and each of its steps score on the test pairs, and where it goes wrong.
- **Experiments:** every model we tried, with a plain explanation of each, Experiment 1 vs Experiment 2, the wrong-job test, and training curves.

## Models

Each step of the checker can use a different model. These are the current choices; the alternatives are tested in Experiment 2, and the best one for each step is kept. Size is the number of parameters (M = million); bigger models are usually more accurate but slower.

| Step | What it does | Current model (size) | Also tested |
|---|---|---|---|
| 1. Find skills | Spots skill words | spaCy + our skill list | JobBERT and ESCOXLM-R skill finders |
| 2. Find candidate lines | Finds resume lines close in meaning to each requirement | BGE-large (335M) | MiniLM (22M), MPNet (110M), mxbai (335M) |
| 3. Re-rank | Puts the most relevant line first | BGE-reranker-v2-m3 (568M) | MiniLM (22M), mxbai (435M) |
| 4. Check the evidence | Decides whether the line proves the requirement | DeBERTa-v3-large (435M) | MiniLM (82M), DeBERTa-v3-base (184M) |
| Trained model | Reads job and resume together and picks a label | DeBERTa-v3-large, trained on our pairs (435M) | MiniLM (22M), JobBERT (110M), BGE-reranker (568M) |

Full model IDs: `BAAI/bge-large-en-v1.5`, `BAAI/bge-reranker-v2-m3`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `jjzha/jobbert_skill_extraction`, `jjzha/escoxlmr_skill_extraction`.

**How a winner is picked.** A model replaces the current one only if its Score is more than 0.03 higher; a tie keeps the current model. The evidence checker stays DeBERTa-v3-large unless something clearly beats it. Choices are made on the training and practice pairs; the test pairs are only used to report the final numbers.

## Data

| Part | Pairs | Used for |
|---|---|---|
| Training | 5,022 | Teaching the trained models and tuning the checker's cut-offs |
| Practice | 1,219 | Picking the best training pass and the best settings |
| Test | 1,759 | Final scores only; no model sees these while learning |

All pairs come from `cnamuangtoun/resume-job-description-fit`. A pair is one resume, one job, and the right label. Test is the dataset's own test split; its training split is divided 80/20 by job, so **no job appears in more than one part**. `nonameee12233/job-resume-matching` supplies the skill list.

**How the numbers are made.** Each model labels every test pair, and we compare its labels with the real ones.

| Number | What it means | Guessing gets | Perfect |
|---|---|---|---|
| **Score** (macro-F1) | Share of right labels, with No Fit, Potential Fit and Good Fit counted equally, so always guessing the most common label scores low. The main number. | about 0.33 | 1.0 |
| **Good beats bad** (ROC-AUC) | Given one Good Fit and one No Fit pair, how often the Good Fit gets the higher score | 0.5 (coin flip) | 1.0 |
| **Drop with wrong job** | We give each resume a random other job and score again. A model that really reads the job should do worse; a drop near 0 means it ignores the job. | - | - |

Differences under about 0.03 are within noise on 1,759 pairs.

## Experiments

### Experiment 1 vs Experiment 2

Experiment 2 replaced every model with a larger one. Model by model:

| Step | Experiment 1 model (size) | Experiment 2 model (size) | What changed |
|---|---|---|---|
| 1. Find skills | spaCy + skill list | same, compared with two skill-finding models | Skill finders tested against the list |
| 2. Find candidate lines | MiniLM (22M) | BGE-large (335M) | 15× larger |
| 3. Re-rank | MiniLM re-ranker (22M) | BGE-reranker-v2-m3 (568M) | 26× larger |
| 4. Check the evidence | MiniLM (82M), then DeBERTa-v3-base (184M) | DeBERTa-v3-large (435M) | Larger, trained on more examples |
| Trained model | DeBERTa-v3-base, fully trained (184M) | DeBERTa-v3-large, add-on layers only (435M) | 2.4× larger; fits a 6 GB GPU |
| Training / practice split | 85 / 15 | 80 / 20 by job | No job shared between parts |
| How models were compared | each run once on all test pairs | one model swapped at a time on 400 test pairs | Score changes come from the swapped model |

### Results so far

| Model | Score | Good beats bad |
|---|---|---|
| **Experiment 1** | | |
| Checker with small models (MiniLM), as downloaded | 0.387 | 0.592 |
| Checker that learned how much each step counts | 0.400 | 0.608 |
| Trained model: DeBERTa-v3-base | 0.430 | 0.665 |
| **Experiment 2** | | |
| Checker with large models, as downloaded | *queued* | *queued* |
| Trained model: DeBERTa-v3-large | **0.439** | **0.702** |
| Model swaps in the checker, skill finding, other trained models | *queued* | |
| **Experiment 3** (branch `model-upgrade-8gb-v2`) | | |
| Checker with the 8 GB model set, as downloaded | 0.361 | 0.539 |
| Trained model: ModernBERT-large NLI | **0.456** | 0.664 |
| ModernBERT plus the simpler models, blended | 0.452 | **0.767** |
| **Simple comparisons** | | |
| Word-count model, resume only (never reads the job) | 0.441 | 0.670 |
| Word-count model, resume and job | 0.436 | 0.647 |
| Random guessing | 0.301 | 0.485 |

A word-count model counts which words appear (like "Python" or "nurse") and learns from the training pairs which words go with each label. The Experiments page shows the same tables, filled in automatically as each run finishes.

### What we learned

- **The labels mostly follow the resume, not the job.** 99.9% of test resumes also appear in training, so a word-count model that never reads the job (0.441) can memorise resumes and beat most real models. The wrong-job test shows which models really read the job: Experiment 2's large trained model fell the most, from 0.439 to 0.328 when given the wrong job (Experiment 1's fell from 0.430 to 0.341).
- **The larger trained model ranks better, not labels better.** DeBERTa-v3-large puts a Good Fit above a No Fit 70% of the time, up from 66.5% and the best of any model, but its Score (0.439) is only 0.009 above Experiment 1's, which is within noise.
- **The labels are noisy.** The same resume gets its usual label only 57% of the time across different jobs, which caps every model's score.
- **Training the large model needed three fixes.** The downloaded model is stored in a low-precision number format, which turned every weight into "not a number" on the first update; it is now loaded in full precision. Updates that would break the weights are now skipped and counted. And the model's last layer had its labels in the opposite order to ours (No Fit sat where Good Fit should be), so it started out believing the opposite; putting them in the right order raised its first-pass practice Score from 0.242 to 0.370.

### Experiment 3: models for an 8 GB GPU

Run on the `model-upgrade-8gb-v2` branch. It tried a different set of models that fit an 8 GB GPU:

- **Checker:** Qwen3-Embedding (0.6B) and the Qwen3 re-ranker (0.6B) tested against BGE, and a zero-shot DeBERTa-v3-large evidence checker. Each swap uses 400 test pairs. The best set was then scored on all test pairs.
- **Trained model:** ModernBERT-large NLI (395M), trained with LoRA. It reads up to 2,048 tokens instead of 512, so most resumes are read whole.
- **Blend:** ModernBERT's answer combined with the word-count model, tuned on the practice pairs.

Model swaps (400 test pairs):

| Checker models | Score | Good beats bad |
|---|---|---|
| BGE-large, BGE-reranker, DeBERTa-v3-large (baseline) | 0.333 | 0.506 |
| Step 2: Qwen3-Embedding instead of BGE-large | 0.324 | 0.515 |
| Step 3: Qwen3 re-ranker instead of BGE-reranker | 0.366 | 0.503 |
| Step 4: zero-shot DeBERTa-v3-large checker | 0.339 | 0.527 |

Each checker step on all 1,759 test pairs, Experiment 1's small models → the 8 GB set:

| Step | Score | Good beats bad |
|---|---|---|
| Whole resume vs whole job (MiniLM → BGE-large) | 0.341 → 0.361 | 0.555 → 0.608 |
| Re-ranking the closest lines (MiniLM → Qwen3) | 0.355 → 0.378 | 0.541 → 0.581 |
| Each requirement vs its closest line | 0.344 → 0.341 | 0.535 → 0.541 |
| Checking a line proves the requirement (MiniLM → DeBERTa-v3-large) | 0.333 → 0.328 | 0.531 → 0.493 |
| Matching skill words (no model) | 0.361 → 0.370 | 0.579 → 0.571 |
| All steps combined | 0.387 → 0.361 | 0.592 → 0.539 |

**What it shows.**
- Larger models help single steps, but the combined checker got worse (0.387 → 0.361). The evidence-checking step falls below a coin flip (0.493).
- ModernBERT scores best of any single trained model (0.456), but within noise of the word-count model that only reads the resume (0.441). It ranks worse than DeBERTa-v3-large (0.664 vs 0.702).
- With the wrong job, ModernBERT drops from 0.456 to 0.352, so it does read the job.
- The blend ranks best of everything (0.767), but part of that comes from the word-count model, which memorises resumes.

The trained model weights are not in the repository; only the results are recorded here.

### How the trained model is trained

The job and resume are joined into one text and cut to 512 tokens (about 400 words). The model is too big to train fully on a 6 GB GPU, so LoRA keeps the original model fixed and trains small add-on layers instead (about 3.5 GB of GPU memory). It makes 3 passes over the training pairs, updating after every 16 pairs, and counts rarer labels more so it does not just guess the common one. After each pass it is scored on the practice pairs; the best pass is kept and then scored once on the test pairs and the wrong-job pairs. Progress is saved every 40 updates, so an interrupted run continues where it stopped.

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
| `uv run ats evaluate --tune` | Score the checker and re-tune its cut-offs on the training pairs |
| `uv run ats train` | Train the classifier (about 2.5 hours on a laptop RTX 3060) |
| `uv run ats experiment <name>` | Run one experiment, for example `tfidf_both`, `screen_bi_mpnet`, `finetune_minilm` |
| `uv run pytest` and `uv run ruff check` | Python tests and lint |
| `npm run lint; npm run typecheck; npm test; npm run e2e` (in `web/`) | Frontend lint, types, component tests, and Playwright browser tests |

## Limitations

- Splitting a job into requirements and matching skills follow fixed rules and miss some formats.
- Reading PDFs can scramble resumes with several columns; the Analyze page lets you fix the text first.
- The dataset's labels are rough and noisy, and resumes repeat between training and test.
- Hiring tools can be unfair to some groups. This project does not check for that.
