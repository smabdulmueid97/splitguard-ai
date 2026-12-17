![SplitGuard AI](docs/banner.svg)

# SplitGuard AI

[![CI](https://github.com/smabdulmueid97/splitguard-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/smabdulmueid97/splitguard-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Licence MIT](https://img.shields.io/badge/licence-MIT-green)
![Network calls 0](https://img.shields.io/badge/network%20calls-0-lightgrey)

A test score means little when 30 of the 200 test rows were already sitting in the training file. SplitGuard compares the two splits before training starts and reports exact copies, near copies, personal data and label shift in one pass, with the row numbers named so the bad rows can be removed in minutes.

![Demo output from the ferry example](docs/demo.png)

The image above comes from `backend/scripts/make_demo_image.py` running the ferry example in `examples/`, where 8 train rows and 6 test rows produce 1 exact leak, 1 near leak at 0.8333 similarity and a score of 12.5 out of 100. No live demo is deployed yet. The page runs locally on port 8000 with the commands below.

## Install in 30 seconds

The engine uses only the Python standard library, so the command line check runs with no install step at all on Python 3.12.

```bash
git clone https://github.com/smabdulmueid97/splitguard-ai.git
cd splitguard-ai
python3 backend/scripts/demo.py
```

The web page needs FastAPI and Uvicorn, which take about 30 seconds to install in a fresh virtual environment.

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn app.main:app --app-dir backend --port 8000
```

Open `http://localhost:8000` and the ferry example loads with its leaks already marked. Docker works too, with `docker compose up` serving the same page on port 8000.

## Use it

- Check your own files with `python3 backend/scripts/check.py train.csv test.csv`, and CSV, JSON lines and JSON array inputs are all accepted.
- Add `--fail-on-leak` in a CI step and the script exits with code 2 when any exact or near leak is found, so a leaked split can block a training run.
- Add `--json report.json` or `--html report.html` when the report needs to be kept, and personal data values stay masked in both files.
- Paste both splits into the web page, one example per line, with an optional label before a pipe character such as `positive | the ferry was fast`.
- Call `POST /api/check` with `train` and `test` lists of `text` and `label` objects when a script needs the report as JSON.
- Run `python3 backend/scripts/evaluate.py` to rebuild the planted leak benchmark and rewrite `results.json`.

## How it works

```mermaid
flowchart LR
    A[Train split] --> B[Normalise text<br/>case, accents, punctuation]
    C[Test split] --> B
    B --> D[Exact match<br/>SHA 256 of normalised text]
    B --> E[Near match<br/>3 word shingles, Jaccard]
    B --> F[Personal data scan<br/>email, phone, card]
    B --> G[Label shift<br/>total variation]
    D --> H[Score out of 100<br/>with grade and verdict]
    E --> H
    F --> H
    G --> H
```

- Normalisation folds case, accents and punctuation away first, so `The Ferry, Fast!` and `the ferry fast` count as the same row.
- Exact leaks are found by hashing the normalised text with SHA 256 and looking each test hash up in the train index.
- Near leaks use sets of 3 word shingles and Jaccard similarity at a threshold of 0.8 by default, and an inverted index means only train rows sharing a shingle with a test row ever get scored.
- Card numbers must pass the Luhn check before they are flagged, which keeps order numbers and passenger counts out of the personal data list.
- The score is auditable arithmetic rather than a model. Exact leakage costs 300 times its share of the test split capped at 50 points, near leakage costs 150 times its share capped at 20, personal data costs 60 times its share capped at 10, and label shift costs 20 times total variation capped at 10.

## Specs

- Benchmark: 400 train rows and 200 test rows of invented sentences built with seed 20261217, with 30 exact copies, 20 near copies and 10 invented email addresses planted in the test split.
- Detection on that benchmark: 30 of 30 exact leaks found, 20 of 20 near leaks found, 10 of 10 personal data rows found, and 0 false exact or near flags among the 140 clean test rows.
- The benchmark split scores 36.2 out of 100 with grade F and verdict leaked, because 50 of its 200 test rows leaked.
- Tests: 28 tests pass under `python -m unittest discover -s backend/tests` with the API dependencies installed, covering normalisation, exact and near leaks, personal data, label shift, scoring, file loading and the API.
- Dependencies: none for the engine and command line, FastAPI plus Uvicorn plus httpx for the web page and API tests.
- Data: every benchmark sentence and ferry review was written for this project, and the only email addresses in the repository use the reserved `example.invalid` domain.

## Rules

- A clean verdict means no leak was found at the chosen threshold in the text column checked. Leakage through images, audio, user ids or timestamps needs a different check.
- Near copies that rewrite most of a sentence fall below the 0.8 shingle threshold, since changing 1 word in the middle of a 10 word sentence already drops similarity to about 0.45.
- Short rows are hard to judge. A 4 word row has only 2 shingles, so one changed word in the middle can drop its similarity to 0.
- The planted benchmark is synthetic and tidy, so 30 of 30 and 20 of 20 measure this set with its final word edits, not messy production data with paraphrases.
- Nothing is stored and nothing leaves the machine, because the engine makes 0 network calls and the API keeps no history between requests.

## Layout

- `backend/app/core.py` holds the engine: normalisation, exact and near leak checks, personal data scan, label shift, scoring and the HTML report.
- `backend/app/main.py` serves the FastAPI endpoints and the static page in `frontend/`.
- `backend/scripts/` holds the command line gate, the demo, the benchmark builder and the demo image renderer.
- `backend/data/benchmark.json` holds the 600 benchmark rows with the planted row numbers, and `results.json` holds the latest measured detection counts.
- `frontend/` holds one HTML page, one stylesheet and one script, with no build step and no framework.
- `examples/` holds the ferry train and test files with the expected output, and `docs/` holds the banner and the demo image.

Built by S M Abdul Mueid. MIT licence, see `LICENSE`.
