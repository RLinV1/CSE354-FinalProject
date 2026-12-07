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

Pairs (one resume, one job, one label) come from `cnamuangtoun/resume-job-description-fit`. A quarter of all resumes are set aside: test keeps only pairs with those resumes and training drops them, so **no resume is in both training and test**, and test jobs never appear in training. Practice uses another 20% of resumes and a quarter of the training jobs, so it is unseen too. `nonameee12233/job-resume-matching` supplies the skill list (3,664 skills from its resumes, minus 47 words that are never a skill alone, like "support" or "analyst").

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

### Results (fair split)

All on the 426 test pairs. Pipeline models are listed for steps 2 and 3.

| Type | Model | Score | Good beats bad |
|---|---|---|---|
| Pipeline | Exp 1: MiniLM, MiniLM, with resume and job length in step 5 (the app) | **0.405** | 0.676 |
| Pipeline | Same, plus extra step counts (separate run) | 0.398 | **0.702** |
| Pipeline | Exp 1 without length in step 5 (earlier run) | 0.366 | 0.628 |
| Pipeline | Exp 2: BGE-large, BGE-reranker, without length (earlier run) | 0.345 | 0.642 |
| Pipeline | Exp 1, NLI decides, fixed 70/30 (earlier version) | 0.358 | 0.594 |
| Pipeline | Exp 2, NLI decides, fixed 70/30 (earlier version) | 0.364 | 0.600 |
| Trained classifier | Exp 1: DeBERTa-v3-base | 0.351 | 0.497 |
| Trained classifier | Exp 2: DeBERTa-v3-large (LoRA) | 0.367 | 0.576 |
| Keyword match | Share of the job's skills found in the resume | 0.376 | 0.627 |
| Comparison | Word-count model, resume and job | **0.431** | 0.639 |
| Comparison | Word-count model, resume only | 0.393 | 0.596 |
| Comparison | Guess from the resume alone | 0.212 | 0.500 |
| Comparison | Random guessing | 0.295 | 0.465 |

A word-count model learns which words (like "Python" or "nurse") go with each label.

### Earlier results (old split)

Kept as a record. 1,759 test pairs, and 99.9% of test resumes were also in training. Pipeline models are listed for steps 2, 3 and 4. Experiment 3 comes from the `model-upgrade-8gb-v2` branch; its model weights are not in the repository.

| Type | Model | Score | Good beats bad |
|---|---|---|---|
| Pipeline | Exp 1: MiniLM, MiniLM, MiniLM NLI | 0.387 | 0.592 |
| Pipeline | Exp 1, learned step weights | 0.400 | 0.608 |
| Pipeline | Exp 2: BGE-large, BGE-reranker, DeBERTa-v3-large NLI | 0.355 | 0.556 |
| Pipeline | Exp 3: BGE-large, Qwen3 re-ranker, DeBERTa-v3-large NLI | 0.361 | 0.539 |
| Trained classifier | Exp 1: DeBERTa-v3-base | 0.430 | 0.665 |
| Trained classifier | Exp 2: DeBERTa-v3-large (LoRA) | 0.438 | 0.702 |
| Trained classifier | Exp 3: ModernBERT-large NLI (LoRA) | 0.456 | 0.664 |
| Keyword match | Share of the job's skills found in the resume | 0.361 | 0.579 |
| Comparison | Word-count model, resume only | 0.441 | 0.670 |
| Comparison | Word-count model, resume and job | 0.436 | 0.647 |
| Comparison | Random guessing | 0.301 | 0.485 |

### What we learned

- **The old split let models memorise resumes.** On the fair split, guessing from the resume alone fell from 0.420 to 0.212, and the trained classifiers fell from 0.43–0.44 to 0.35–0.37. DeBERTa-v3-base now ranks no better than a coin flip (0.497).
- **Practice pairs also leaked jobs.** Practice jobs were in training, so practice Scores looked fine while test Scores fell. Practice now uses unseen resumes and unseen jobs.
- **The pipeline barely moved (0.35–0.41 on both splits),** since its models are not trained on our pairs.
- **Nothing clearly wins on the fair split.** The word-count model reading both texts scores best (0.431) and the pipeline with length ranks best (0.702), but most rows are within noise of each other.
- **Our skill list beats both skill-finding models.** On 300 job ads from `nonameee12233/job-resume-matching`, it scores 0.209 F1 against JobBERT 0.142 and ESCOXLM-R 0.123. Those job ads are all in capitals, which JobBERT cannot read, so the models get lowercased text. The list wins because it was collected from the same dataset's resumes, so it names skills the way the answers do, while the models tag phrases like "building data pipelines". Its limit: it only finds skills it already knows, and about half the listed skills are not in it. Skipping 47 words that are never a skill alone raised our list from 0.179; on 300 other ads, where the words were not picked, it went from 0.166 to 0.193.
- **Bigger models did not help the pipeline.** Experiment 2 scores below Experiment 1. Replacing the NLI step with a re-ranker cut-off scored the same and needs one model fewer.
- **Training the large model took three fixes:** load it in full precision (half precision turned weights into "not a number"), skip updates that would break the weights, and put its labels in our order (raised the first-pass practice Score from 0.242 to 0.370).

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
| `uv run ats evaluate --tune --no-overlap` | Score the pipeline on the fair split and re-tune its cut-offs and weights |
| `uv run ats train` | Train the classifier (about 2.5 hours on a laptop RTX 3060) |
| `uv run ats experiment <name> --no-overlap` | Run one experiment on the fair split, e.g. `tfidf_both`, `pipeline_minilm` |
| `uv run pytest`, `uv run ruff check` | Python tests and lint |
| `npm run lint; npm run typecheck; npm test; npm run e2e` (in `web/`) | Frontend checks |

## Limitations

- Requirement splitting and skill matching follow fixed rules and miss some formats.
- PDFs with several columns can come out scrambled; the Analyze page lets you fix the text.
- The labels are noisy, and the fair test set is small (426 pairs).
- Not checked for unfairness to any group.
