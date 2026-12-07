# File structure

What each file in the repository does. Trained models and downloaded datasets are not in the repository: models are saved under `%LOCALAPPDATA%\cse354`, and datasets download from Hugging Face on first use.

```
CSE354/
├── src/ats_analyzer/   Python package: the pipeline, training, evaluation and the web API
├── web/                React web app (Analyze, Results, Experiments pages)
├── ui/  app.py         Older Streamlit app
├── tests/              Python tests
├── results/            Recorded scores the app shows
├── samples/            Sample resumes and jobs
├── data/               Requirement labelling sheet
├── docs/               This file and page screenshots
├── pyproject.toml      Python dependencies and the `ats` command
└── uv.lock             Exact Python package versions
```

## `src/ats_analyzer/` (Python package)

| File | What it does |
|---|---|
| `cli.py` | The `ats` command: `analyze`, `evaluate`, `train`, `experiment`, `serve` |
| `api.py` | FastAPI server. Serves the web app and its data: `/api/analyze`, `/api/document`, `/api/results`, `/api/experiments`, `/api/presets`, `/api/health` |
| `report.py` | Runs the whole pipeline on one pair: requirement status from the re-ranker's cut-offs, then step 5's learned weights (step scores plus resume and job length) give the score out of 100 and fit label. Also lists missing skills and asks the trained model for its label |
| `extract.py` | Step 1. Splits the job into requirements and the resume into lines (spaCy), finds skills and degrees, and counts matching skill words |
| `match.py` | Steps 2 and 3. Loads the models (MiniLM by default), finds the resume lines closest to each requirement, re-ranks them, and compares whole documents |
| `train.py` | Trains the classifier (fair split: unseen resumes in test, unseen resumes and jobs in practice; LoRA; checkpoints), scores it, and loads it for the app |
| `evaluate.py` | Scores the pipeline and each step on the test pairs, tunes its cut-offs and step-5 weights, and writes the files in `results/` |
| `experiments.py` | Every experiment (word-count models, model swaps, trained models, skill finding). Saves each to `results/no_overlap/` (fair split) or `results/experiments/` (old split) and reads them back for the app |
| `data.py` | Loads both datasets and builds the skill list |
| `documents.py` | Reads uploaded PDF and text files |
| `config.json` | The pipeline's tuned settings: the re-ranker cut-offs and step 5's learned weights |
| `skills.json` | The 3,711-skill list used to find skill words |

## `web/` (React app)

| File | What it does |
|---|---|
| `src/main.tsx` | Starts the app and loads the font |
| `src/App.tsx` | Header, page links and routes |
| `src/api.ts` | Types for the server's data, fetch helper, number formatting, and plain names for each pipeline step |
| `src/components.tsx` | Shared pieces: page sections, metric tiles, data tables, loading state |
| `src/chart.ts` | Chart colours and axis style |
| `src/styles.css` | All styling (dark graphite and green theme) |
| `src/pages/Analyze.tsx` | Paste, upload or pick a resume and job; shows both answers and a card per requirement |
| `src/pages/SampleLibrary.tsx` | The sample picker on the Analyze page |
| `src/pages/Results.tsx` | How the pipeline and each step score on the test pairs, and where it goes wrong |
| `src/pages/Experiments.tsx` | Every experiment on the fair split, the old-split record, Experiment 1 vs 2 vs 3, the wrong-job test, training curves |
| `src/**/*.test.tsx` | Component tests (Vitest) |
| `src/test/` | Test setup and a fake `fetch` |
| `e2e/mocked.spec.ts` | Browser tests against saved server responses |
| `e2e/live.spec.ts` | Browser tests against the real server and models |
| `e2e/fixtures/` | Saved server responses for the mocked tests |
| `index.html`, `public/favicon.svg` | Page shell and icon |
| `package.json`, `package-lock.json` | Dependencies and the `lint`, `typecheck`, `test`, `e2e`, `build` scripts |
| `vite.config.ts`, `tsconfig*.json`, `eslint.config.js`, `playwright.config.ts` | Build, type-check, lint and browser-test settings |

## `ui/` and `app.py` (Streamlit app)

The first version of the app, still runnable with `streamlit run app.py`. `app.py` sets up the pages, `ui/analyze.py` and `ui/results.py` are the two pages, and `ui/common.py` holds shared loading code. The React app replaces it.

## `tests/`

One test file per module, named `test_<module>.py`. Run the quick ones with `uv run pytest -m "not models"`; the rest load the real models.

## `results/`

| File | What it holds |
|---|---|
| `no_overlap/*.json` | One record per experiment on the fair split: test scores, wrong-job scores, training history, models and settings. The Experiments page's main table |
| `experiments/*.json` | The same records from the old split, kept as a record, plus the skill-finding comparison |
| `primary.csv` | Each pipeline step's score on the fair-split test pairs; `combined` is the app's pipeline |
| `extraction.csv` | How many of the dataset's listed skills our skill finding catches |
| `confusion.csv` | The pipeline's labels vs the real labels |
| `metadata.json` | Dataset versions, models and settings used for these results |
| `results.md` | The same results as one readable page |

## Other folders

| Path | What it is |
|---|---|
| `samples/resume.txt`, `samples/job.txt` | One example pair for the command line and the live browser tests |
| `samples/synthetic/` | The sample library: 5 jobs, 15 resumes and `labels.csv` with the fit we expect for each. Only used as a picker, never to test models |
| `data/gold_requirements_to_label.csv` | Requirement and evidence-line pairs to label by hand, for checking the re-ranker's cut-off |
| `docs/workflow/` | Screenshots of the app's pages |
