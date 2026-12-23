# Credit Risk Scorecard

A credit risk scoring pipeline built on the
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
dataset. It follows the standard scorecard workflow used in consumer
lending: WOE/IV binning, feature selection, a points-scaled logistic
regression, an XGBoost model fitted for comparison, and PSI-based
stability monitoring. The trained model is served through a FastAPI
endpoint and a Streamlit dashboard.

Built with pandas, numpy, scikit-learn, statsmodels, XGBoost, matplotlib,
FastAPI and Streamlit. Tests run on every push via GitHub Actions.

![CI](https://github.com/AmirRedox2008/credit-risk-scorecard/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Data

The dataset (~307k loan applications, 122 columns, binary `TARGET` where
1 = default) is not included in the repository. Download it with:

```bash
python scripts/download_data.py
```

This requires a free Kaggle account and API token — see `data/README.md`.
The repository can also be verified without the dataset:
`scripts/smoke_test.py` runs the whole pipeline on synthetic data.

## Pipeline

```
application_train.csv
 ├── preprocessing      sentinel values -> NaN, columns > 60% missing dropped
 ├── WOE/IV binning     quantile cuts merged to a monotone WOE trend;
 │                      categorical attributes ordered by bad rate;
 │                      missing values kept in their own bin
 ├── feature selection  IV >= 0.02, greedy correlation filter (|rho| < 0.7)
 ├── logistic regression on WOE features
 │     - iterative removal of non-significant (p > 0.05) and
 │       wrong-signed coefficients
 │     - points scaling: Score = Offset - Factor * ln(odds_bad)
 │       (600 points = odds GOOD:BAD of 19:1, 20 points per odds doubling)
 ├── XGBoost challenger fitted on one-hot features, same holdout
 └── PSI monitoring     scores and features, train vs holdout,
                        thresholds 0.10 / 0.25
```

## Repository layout

```
├── config/config.yaml          # hyperparameters, scaling and decision bands
├── data/README.md              # how to obtain the dataset
├── src/
│   ├── binning.py              # WOE/IV binning (numeric + categorical)
│   ├── selection.py            # IV filter and correlation filter
│   ├── scorecard.py            # logistic scorecard, points scaling, points table
│   ├── challenger.py           # XGBoost wrapper, model comparison
│   ├── psi.py                  # Population Stability Index
│   ├── evaluation.py           # AUC / Gini / KS, lift table, plots
│   ├── preprocessing.py        # sentinel handling, missing-column pruning
│   └── pipeline.py             # raw application rows -> score
├── notebooks/                  # 01 EDA ... 04 challenger + PSI
├── scripts/
│   ├── download_data.py        # Kaggle download
│   ├── run_pipeline.py         # training run -> models/ and reports/
│   ├── smoke_test.py           # full pipeline on synthetic data
│   └── make_notebooks.py       # regenerates the notebooks
├── app/dashboard.py            # Streamlit dashboard
├── api/                        # FastAPI service and Dockerfile
└── tests/                      # pytest suite
```

## Getting started

Requirements: Python 3.10+.

```bash
pip install -r requirements.txt
```

### 1. Run tests (no data required)

```bash
python scripts/smoke_test.py
pytest tests/ -v
```

### 2. Download data and train

```bash
python scripts/download_data.py
python scripts/run_pipeline.py
```

The training run writes model artifacts to `models/` and reports (points
table, IV ranking, PSI tables, plots, model comparison) to `reports/`.

### 3. Serve

REST API:

```bash
uvicorn api.main:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"features": {"AMT_CREDIT": 500000, "AMT_INCOME_TOTAL": 180000,
                    "DAYS_BIRTH": -12000, "DAYS_EMPLOYED": -2000}}'
```

The endpoint accepts partial payloads: request fields that were not seen
in training fall back to the binner's Missing bin.

Dashboard:

```bash
streamlit run app/dashboard.py
```

Docker:

```bash
docker build -t credit-scorecard-api -f api/Dockerfile .
docker run -p 8000:8000 credit-scorecard-api
```

## Method notes

- **Binning.** Each numeric column is cut into up to 10 quantile bins;
  adjacent bins are merged until every bin holds at least 5% of the
  population and the WOE trend is monotone. Categorical attributes are
  ordered by observed bad rate and merged with the same rules. Missing
  values are not imputed — they form a separate bin, so incomplete
  records still receive a defined score.
- **Score scaling.** With the default parameters (PDO = 20, base score
  600, base odds 19:1) doubling the borrower odds adds 20 points; a unit
  test pins this property. The per-feature, per-bin point allocation is
  exported to `reports/scorecard_points.csv`.
- **Champion / challenger.** The logistic scorecard and XGBoost are
  evaluated on the same stratified holdout; AUC, Gini and KS for both are
  written to `reports/model_comparison.csv`.
- **PSI.** Home Credit has no time dimension, so the random 20% holdout
  is used as a monitoring proxy. In production the same function would be
  applied to fresh monthly vintages.

## Results

Metrics depend on the split and configuration; reproduce them with the
commands above. As a reference point, publicly reported WOE/logistic
scorecards on this dataset typically reach AUC ≈ 0.72–0.76 and
KS ≈ 0.28–0.34, with tuned gradient boosting slightly above that.

## Acknowledgements

- Dataset: [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle)
- The step-by-step layout (EDA → binning → scorecard → challenger → PSI)
  follows the structure of
  [ssuvendu10/credit-risk-scorecard-model](https://github.com/ssuvendu10/credit-risk-scorecard-model)
  and conventions from the
  [scorecardpy](https://github.com/ShichenXie/scorecardpy) package.
  The implementation in this repository was written from scratch.

## License

MIT
