# Resume ATS Analyzer

CSE354 NLP project. Give it a resume and a job description: it shows which requirements the resume proves, nearly proves or misses, and labels the pair No Fit, Potential Fit or Good Fit. A course project, not a hiring tool.

## How the app works

Two answers, side by side:

1. **Step-by-step checker (our pipeline).** Splits the job into requirements and looks for a resume line that proves each one. Models are used as downloaded; only a few cut-offs are tuned. It can point at its evidence.
2. **Trained model (the classifier).** One model trained on our labeled pairs. Reads job and resume together and picks a label. It cannot point at evidence.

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
- **Analyze:** paste, upload or pick a sample (15 resumes and 5 jobs we wrote, not used for testing). Shows the score, a card per requirement, missing skills and the trained model's label.
- **Results:** how the checker and each step score on the test pairs.
- **Experiments:** every model we tried, the wrong-job test and training curves.

What each file does: [docs/STRUCTURE.md](docs/STRUCTURE.md).

## Models

Size is the number of parameters (M = million).

| Step | What it does | Current model (size) | Also tested |
|---|---|---|---|
| 1. Find skills | Spots skill words | spaCy + our skill list | JobBERT and ESCOXLM-R skill finders |
| 2. Find candidate lines | Finds resume lines close in meaning to each requirement | BGE-large (335M) | MiniLM (22M), Qwen3-Embedding (0.6B) |
| 3. Re-rank | Puts the most relevant line first | BGE-reranker-v2-m3 (568M) | MiniLM (22M), Qwen3 re-ranker (0.6B) |
| 4. Check the evidence | Decides whether the line proves the requirement | DeBERTa-v3-large (435M) | MiniLM (82M), DeBERTa-v3-base (184M) |
| Trained model | Reads job and resume together and picks a label | DeBERTa-v3-large, trained on our pairs (435M) | MiniLM (22M), JobBERT (110M), BGE-reranker (568M) |

Full IDs: `BAAI/bge-large-en-v1.5`, `BAAI/bge-reranker-v2-m3`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `jjzha/jobbert_skill_extraction`, `jjzha/escoxlmr_skill_extraction`.

A model replaces the current one only if its Score is more than 0.03 higher. Choices use training and practice pairs; test pairs only report final numbers.

## Data

| Part | Pairs | Used for |
|---|---|---|
| Training | 5,022 | Training models, tuning the checker's cut-offs |
| Practice | 1,219 | Picking the best training pass and settings |
| Test | 1,759 | Final scores only |

Pairs (one resume, one job, one label) come from `cnamuangtoun/resume-job-description-fit`. Test is its own test split; its training split is divided 80/20 by job, so **no job is in more than one part**. `nonameee12233/job-resume-matching` supplies the skill list (3,711 skills from its resumes), the skill-finding check and the resume-ranking check.

| Number | Meaning | Guessing | Perfect |
|---|---|---|---|
| **Score** (macro-F1) | Share of right labels, each label counted equally. The main number. | ~0.33 | 1.0 |
| **Good beats bad** (ROC-AUC) | How often a Good Fit pair scores above a No Fit pair | 0.5 | 1.0 |
| **Drop with wrong job** | Score lost when each resume gets a random other job; near 0 means the model ignores the job | - | - |

Differences under about 0.03 are noise.

## Experiments

### Experiment 1 vs 2 vs 3

| Step | Experiment 1 (size) | Experiment 2 (size) | Experiment 3 (size) |
|---|---|---|---|
| Goal | get it working with small models | strongest models for a 6 GB GPU | best models for an 8 GB GPU, read whole resumes |
| 1. Find skills | spaCy + skill list | same, plus two skill-finding models to compare | spaCy + skill list |
| 2. Find candidate lines | MiniLM (22M) | BGE-large (335M) | BGE-large (335M), with its query prefix |
| 3. Re-rank | MiniLM (22M) | BGE-reranker-v2-m3 (568M) | Qwen3 re-ranker (0.6B) |
| 4. Check the evidence | MiniLM (82M), then DeBERTa-v3-base (184M) | DeBERTa-v3-large (435M) | DeBERTa-v3-large (435M) |
| Trained model | DeBERTa-v3-base, every weight (184M) | DeBERTa-v3-large, LoRA (435M) | ModernBERT-large NLI, LoRA (395M), 2,048 tokens |
| Training / practice split | 85 / 15 | 80 / 20 by job | 80 / 20 by job |
| Comparing models | each on all test pairs | each on all test pairs | one model swapped at a time, 400 test pairs |

### Results

All on the 1,759 test pairs.

**Step-by-step checker (pipeline)**

| Experiment | Models (steps 2, 3, 4) | Score | Good beats bad |
|---|---|---|---|
| 1 | MiniLM, MiniLM, MiniLM | 0.387 | 0.592 |
| 1, learned step weights | MiniLM, MiniLM, MiniLM | **0.400** | **0.608** |
| 2 | BGE-large, BGE-reranker, DeBERTa-v3-large | 0.355 | 0.556 |
| 3 | BGE-large, Qwen3 re-ranker, DeBERTa-v3-large | 0.361 | 0.539 |

**Trained classifier**

| Experiment | Model | Score | Good beats bad |
|---|---|---|---|
| 1 | DeBERTa-v3-base | 0.430 | 0.665 |
| 2 | DeBERTa-v3-large (LoRA) | 0.439 | **0.702** |
| 3 | ModernBERT-large NLI (LoRA) | **0.456** | 0.664 |

**Keyword match only (no model)**

| Method | Score | Good beats bad |
|---|---|---|
| Share of the job's skills found in the resume | 0.361 | 0.579 |

**Simple comparisons**

| Method | Score | Good beats bad |
|---|---|---|
| Word-count model, resume only | 0.441 | 0.670 |
| Word-count model, resume and job | 0.436 | 0.647 |
| Random guessing | 0.301 | 0.485 |

A word-count model learns which words (like "Python" or "nurse") go with each label. Not run yet: the skill-finding models and the MiniLM, JobBERT and BGE-reranker classifiers.

### What we learned

- **Resumes repeat between training and test.** 99.9% of test resumes are also in training, so the resume-only word-count model (0.441) beats most real models by memorising them. Test jobs never appear in training.
- **The resume alone predicts the label 57% of the time;** the job decides the rest. With the wrong job, DeBERTa-v3-large falls from 0.439 to 0.328, so it does read the job.
- **Bigger checker models made the checker worse.** Experiments 2 and 3 score below the small MiniLM checker and below keyword matching alone. Evidence checking (DeBERTa-v3-large) is worse than a coin flip (0.480).
- **Bigger trained models rank better, not label better.** DeBERTa-v3-large ranks best (0.702), but every classifier's Score is within noise of the resume-only word-count model.
- **Training the large model took three fixes:** load it in full precision (half precision turned weights into "not a number"), skip updates that would break the weights, and put its labels in our order (raised the first-pass practice Score from 0.242 to 0.370).

### Experiment 3: models for an 8 GB GPU

From the `model-upgrade-8gb-v2` branch. It tried Qwen3 models (0.6B) in the checker, a zero-shot DeBERTa-v3-large evidence checker, and ModernBERT-large NLI (395M) as the trained model, reading up to 2,048 tokens instead of 512. Model weights are not in the repository.

Model swaps (400 test pairs):

| Checker models | Score | Good beats bad |
|---|---|---|
| BGE-large, BGE-reranker, DeBERTa-v3-large (baseline) | 0.333 | 0.506 |
| Step 2: Qwen3-Embedding | 0.324 | 0.515 |
| Step 3: Qwen3 re-ranker | 0.366 | 0.503 |
| Step 4: zero-shot DeBERTa-v3-large | 0.339 | 0.527 |

Each step on all test pairs, Experiment 1 → 8 GB set:

| Step | Score | Good beats bad |
|---|---|---|
| Whole resume vs whole job (MiniLM → BGE-large) | 0.341 → 0.361 | 0.555 → 0.608 |
| Re-ranking (MiniLM → Qwen3) | 0.355 → 0.378 | 0.541 → 0.581 |
| Each requirement vs its closest line | 0.344 → 0.341 | 0.535 → 0.541 |
| Checking the evidence (MiniLM → DeBERTa-v3-large) | 0.333 → 0.328 | 0.531 → 0.493 |
| Matching skill words | 0.361 → 0.370 | 0.579 → 0.571 |
| All steps combined | 0.387 → 0.361 | 0.592 → 0.539 |

- Bigger models help single steps, but the combined checker got worse; evidence checking falls below a coin flip.
- ModernBERT has the best Score (0.456), within noise of the resume-only word-count model, and ranks worse than DeBERTa-v3-large. With the wrong job it drops to 0.352.
- The blend ranks best (0.767), partly from the word-count model memorising resumes.

### How the trained model is trained

Job and resume are joined and cut to 512 tokens (about 400 words). LoRA trains small add-on layers instead of the whole model, so it fits a 6 GB GPU. 3 passes, updates every 16 pairs, rarer labels weighted more. The pass with the best practice Score is tested once on the test and wrong-job pairs. Progress saves every 40 updates.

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

| Command | What it does |
|---|---|
| `uv run ats analyze samples/resume.txt samples/job.txt` | Analyze one pair |
| `uv run ats evaluate --tune` | Score the checker and re-tune its cut-offs |
| `uv run ats train` | Train the classifier (about 2.5 hours on a laptop RTX 3060) |
| `uv run ats experiment <name>` | Run one experiment, e.g. `tfidf_both`, `screen_bi_mpnet` |
| `uv run pytest`, `uv run ruff check` | Python tests and lint |
| `npm run lint; npm run typecheck; npm test; npm run e2e` (in `web/`) | Frontend checks |

## Limitations

- Requirement splitting and skill matching follow fixed rules and miss some formats.
- PDFs with several columns can come out scrambled; the Analyze page lets you fix the text.
- The labels are noisy, and resumes repeat between training and test.
- Not checked for unfairness to any group.
