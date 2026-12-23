# Credit Risk Scorecard

A production-grade **credit scoring system** built with the classic ML stack
(`numpy` / `pandas` / `scikit-learn` / `matplotlib`): monotonic **WOE/IV
binning**, a points-based **logistic regression scorecard**, an **XGBoost
challenger**, **PSI drift monitoring**, a **FastAPI** scoring service and a
**Streamlit** dashboard - all wired into CI.

![CI](https://github.com/AmirRedox2008/credit-risk-scorecard/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Author:** [AmirRedox2008](https://github.com/AmirRedox2008)

---

## Why this project

Consumer-lending scorecards are a different discipline from "kaggle ML":
the model must be *monotone*, *explainable*, *point-mapped* and *monitored*
for drift. This repo implements the full industry workflow end to end:

```
raw application data
        |
  preprocessing (sentinels -> NaN, high-missing columns dropped)
        |
  monotonic WOE/IV binning  (numeric + categorical, Missing gets its own bin)
        |
  IV ranking + correlation filter  ->  feature selection
        |
  logistic regression  (negative-coefficient constraint, p-value pruning)
        |
  points scaling  (600 pts = odds GOOD:BAD 19:1, PDO = 20)
        |                                    \
  PSI monitoring (train vs OOT)         XGBoost challenger (shadow model)
        |                                    /
  FastAPI /score  +  Streamlit dashboard  +  pytest + GitHub Actions CI
```

## Project structure

```
├── config/config.yaml          # all hyperparameters and scorecard scaling
├── data/README.md              # how to download the Kaggle data (never committed)
├── src/
│   ├── binning.py              # WOEBinner: monotonic WOE/IV, Missing-aware bins
│   ├── selection.py            # IV filter + greedy correlation filter
│   ├── scorecard.py            # LR scorecard + PDO points scaling + points table
│   ├── challenger.py           # XGBoost wrapper + champion/challenger comparison
│   ├── psi.py                  # Population Stability Index + thresholds
│   ├── evaluation.py           # AUC / Gini / KS, lift table, plots
│   ├── preprocessing.py        # sentinel replacement, missing-column pruning
│   └── pipeline.py             # raw rows -> score, single picklable artifact
├── notebooks/                  # 01 EDA ... 04 challenger + PSI (step-by-step)
├── scripts/
│   ├── download_data.py        # Kaggle API download
│   ├── run_pipeline.py         # full training run -> models/ + reports/
│   ├── smoke_test.py           # full-stack test on synthetic data (no Kaggle needed)
│   └── make_notebooks.py       # regenerates the notebooks
├── app/dashboard.py            # Streamlit: scoring, decision mix, PSI, points table
├── api/main.py + Dockerfile    # FastAPI /score, /score-batch, /health
└── tests/                      # 21 pytest tests incl. scaling maths and API
```

## Quickstart

```bash
git clone https://github.com/AmirRedox2008/credit-risk-scorecard.git
cd credit-risk-scorecard
pip install -r requirements.txt

# 1) verify the stack without any data
python scripts/smoke_test.py
pytest tests/ -v

# 2) download the Home Credit Default Risk dataset (Kaggle token required)
python scripts/download_data.py

# 3) train scorecard + challenger, export artifacts and reports
python scripts/run_pipeline.py

# 4) serve it
uvicorn api.main:app --reload --port 8000     # REST API
streamlit run app/dashboard.py                # dashboard
```

Docker (API only):

```bash
docker build -t credit-scorecard-api -f api/Dockerfile .
docker run -p 8000:8000 credit-scorecard-api
```

## Method highlights

**WOE/IV binning (`src/binning.py`)** - numeric columns are cut into
quantile bins and adjacent bins are merged until the Weight-of-Evidence
trend is monotonic and every bin holds >= 5% of the population;
categorical attributes are ordered by bad rate and merged with the same
rules. Missing values are never imputed - they get their own `Missing`
bin, which keeps scoring well-defined for real (incomplete) applications.
Empty bins are smoothed with the classic +0.5 correction.

**Scorecard scaling (`src/scorecard.py`)** - the fitted LR is mapped to
points with the Siddiqi convention:

```
Score = Offset - Factor * ln(odds_bad)      Factor = PDO / ln(2)
Offset = base_score - Factor * ln(base_odds_good)
```

Defaults: `base_score = 600` at odds GOOD:BAD of `19:1`, `PDO = 20` ->
doubling the odds is always worth exactly 20 points (enforced by a unit
test). Every feature gets a transparent points-per-bin table
(`reports/scorecard_points.csv`).

**Champion / challenger** - XGBoost with `scale_pos_weight` and early
stopping shadows the scorecard; the AUC/Gini/KS delta is reported on the
holdout so the explainability-vs-accuracy trade-off is explicit.

**PSI monitoring (`src/psi.py`)** - score and feature drift with the
standard thresholds: stable < 0.10, warning 0.10-0.25, action >= 0.25.

## Results

Run `python scripts/run_pipeline.py` to reproduce the metrics on the full
dataset and export `reports/model_comparison.csv`. For reference, publicly
reported benchmarks for well-tuned WOE/LR scorecards on Home Credit
Default Risk land around **AUC 0.72-0.76 / KS 0.28-0.34**, with tuned
gradient boosting challengers slightly higher - the exact numbers depend
on the feature set and split, which is why this repo exports them as a
reproducible artifact rather than hard-coding them here.

## API example

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"features": {"AMT_CREDIT": 500000, "AMT_INCOME_TOTAL": 180000,
                    "DAYS_BIRTH": -12000, "DAYS_EMPLOYED": -2000}}'
```

```json
{"score": 613, "probability_default": 0.0631, "decision": "APPROVE"}
```

Partial payloads are accepted - missing training columns fall back to the
binner's Missing bin, exactly like real applications with empty fields.

## Acknowledgements

- Dataset: [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle)
- The step-by-step project layout (EDA -> binning -> scorecard -> challenger -> PSI)
  was inspired by [ssuvendu10/credit-risk-scorecard-model](https://github.com/ssuvendu10/credit-risk-scorecard-model)
  and the classic [scorecardpy](https://github.com/ShichenXie/scorecardpy) package;
  all code in this repository was written from scratch.

## License

MIT
