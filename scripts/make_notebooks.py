"""Generate the step-by-step Jupyter notebooks (01 EDA ... 04 challenger/PSI).

The notebooks are thin, narrated wrappers around the ``src`` package, so
the logic lives in tested modules while the notebooks show the workflow.

    python scripts/make_notebooks.py
"""

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def nb(cells: list) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


HEADER = """import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_config
from src.preprocessing import load_application, replace_anomalies, drop_high_missing

CFG = load_config()
TARGET = CFG["data"]["target"]
ID_COL = CFG["data"]["id_column"]

df = load_application("data/raw/application_train.csv")
df = replace_anomalies(df, CFG["preprocessing"]["anomaly_values"])
df = drop_high_missing(df, CFG["preprocessing"]["missing_threshold"], keep=(TARGET, ID_COL))
print(f"clean shape: {df.shape}")
"""

NB01 = nb([
    md("# 01 - Exploratory Data Analysis\n\n"
       "Home Credit Default Risk: ~307k loans, binary `TARGET` (1 = default).\n\n"
       "Run the notebook locally after downloading the data (`python scripts/download_data.py`)."),
    md("## Setup and load"),
    code(HEADER),
    md("## Target balance"),
    code("rate = df[TARGET].mean()\n"
         "print(f\"bad rate: {rate:.2%}  ->  imbalance ratio 1:{int(1 / (1 - rate)) if rate < 0.5 else 'n/a'}\")\n"
         "\n"
         "fig, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)\n"
         "df[TARGET].value_counts(normalize=True).plot(kind=\"bar\", ax=ax, color=[\"#2e7d32\", \"#c62828\"])\n"
         "ax.set_xticklabels([\"GOOD (0)\", \"BAD (1)\"])\n"
         "ax.set_title(\"Target distribution\")\n"
         "plt.show()"),
    md("## Missing values (top 25 columns)"),
    code("missing = df.isna().mean().sort_values(ascending=False).head(25)\n"
         "fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)\n"
         "ax.barh(missing.index[::-1], missing.values[::-1], color=\"#1565c0\")\n"
         "ax.set_xlabel(\"missing share\")\n"
         "ax.set_title(\"Top-25 columns by missingness (after cleaning)\")\n"
         "plt.show()"),
    md("## Numeric profile of key application fields"),
    code("key_cols = [c for c in [\n"
         "    \"AMT_CREDIT\", \"AMT_ANNUITY\", \"AMT_INCOME_TOTAL\", \"AMT_GOODS_PRICE\",\n"
         "    \"DAYS_BIRTH\", \"DAYS_EMPLOYED\", \"CNT_CHILDREN\",\n"
         "] if c in df.columns]\n"
         "df[key_cols + [TARGET]].groupby(TARGET).median().T"),
    md("## Age at application vs default rate\n\n"
       "``DAYS_BIRTH`` is negative (days before application); younger borrowers default more."),
    code("age_years = (-df[\"DAYS_BIRTH\"] / 365.25).rename(\"age\")\n"
         "bins = pd.cut(age_years, bins=np.arange(20, 72, 5))\n"
         "profile = df[TARGET].groupby(bins, observed=True).mean()\n"
         "\n"
         "fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)\n"
         "profile.plot(kind=\"bar\", ax=ax, color=\"#c62828\")\n"
         "ax.set_ylabel(\"default rate\")\n"
         "ax.set_title(\"Default rate by age band\")\n"
         "plt.show()"),
    md("**Takeaway:** monotone risk structure like this is exactly what WOE binning will "
       "capture per feature - see notebook 02."),
])

NB02 = nb([
    md("# 02 - Monotonic WOE/IV binning\n\n"
       "Every feature (numeric *and* categorical) is mapped to ordered bins whose "
       "Weight of Evidence trend is forced to be monotonic, and missing values get "
       "their own bin. Implementation: `src/binning.py`."),
    md("## Setup, clean, split"),
    code(HEADER + "\n"
         "from sklearn.model_selection import train_test_split\n"
         "from src.binning import WOEBinner\n"
         "\n"
         "train_df, oot_df = train_test_split(\n"
         "    df.drop(columns=[ID_COL]), test_size=0.20,\n"
         "    stratify=df[TARGET], random_state=42)\n"
         "X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]\n"
         "print(train_df.shape, oot_df.shape)"),
    md("## Fit the binner"),
    code("binner = WOEBinner(max_bins=CFG[\"binning\"][\"max_bins\"],\n"
         "                 min_bin_rate=CFG[\"binning\"][\"min_bin_rate\"],\n"
         "                 monotonic=CFG[\"binning\"][\"monotonic\"])\n"
         "binner.fit(X_train, y_train)\n"
         "print(f\"binned {len(binner.feature_names_)} features\")"),
    md("## Information value ranking"),
    code("from src.evaluation import plot_iv_ranking\n"
         "\n"
         "iv = binner.iv_ranking()\n"
         "iv.head(20)"),
    code("plot_iv_ranking(iv, top=20)\n"
         "plt.show()"),
    md("## WOE trend of the strongest features\n\n"
       "WOE above 0 = safer than average, below 0 = riskier. The trend must be monotone."),
    code("from src.evaluation import plot_woe_trend\n"
         "\n"
         "top_feats = iv.head(6)[\"feature\"].tolist()\n"
         "plot_woe_trend(binner, top_feats)\n"
         "plt.show()"),
    md("## One bin table in detail"),
    code("binner.tables_[top_feats[0]]"),
    md("**Why monotonic?** Non-monotone WOE produces non-interpretable scorecards and "
       "is usually rejected by model-risk committees; the merge algorithm in "
       "`src/binning.py` merges adjacent bins until the trend is clean."),
])

NB03 = nb([
    md("# 03 - Logistic regression scorecard with points\n\n"
       "Champion model: LR on WOE features, scaled so that **600 points = odds "
       "GOOD:BAD of 19:1** and every **20 points double the odds** (PDO=20). "
       "Implementation: `src/scorecard.py`."),
    md("## Fit binner + scorecard end-to-end"),
    code(HEADER + "\n"
         "from sklearn.model_selection import train_test_split\n"
         "from src.pipeline import CreditScorecardPipeline\n"
         "from src.evaluation import classification_metrics, plot_roc, plot_ks, plot_score_distribution\n"
         "\n"
         "train_df, oot_df = train_test_split(\n"
         "    df.drop(columns=[ID_COL]), test_size=0.20,\n"
         "    stratify=df[TARGET], random_state=42)\n"
         "\n"
         "pipe = CreditScorecardPipeline(\n"
         "    binner_kwargs=CFG[\"binning\"],\n"
         "    scorecard_kwargs=CFG[\"scorecard\"],\n"
         "    min_iv=CFG[\"selection\"][\"min_iv\"],\n"
         "    max_corr=CFG[\"selection\"][\"max_correlation\"])\n"
         "pipe.fit(train_df.drop(columns=[TARGET]), train_df[TARGET])\n"
         "print(\"selected features:\", pipe.selected_features_)"),
    md("## Model summary (coefficients and p-values)\n\n"
       "All coefficients are negative by construction: higher WOE (safer bin) must "
       "lower the probability of default."),
    code("pipe.scorecard_.model_summary_"),
    code("print(\"dropped during refinement (sign / p-value):\", pipe.scorecard_.dropped_)"),
    md("## The points table - the actual scorecard"),
    code("points = pipe.scorecard_.points_table(pipe.binner_)\n"
         "points.head(25)"),
    md("## Evaluate on the OOT holdout"),
    code("X_oot, y_oot = oot_df.drop(columns=[TARGET]), oot_df[TARGET]\n"
         "p_oot = pipe.predict_proba(X_oot)\n"
         "scores_oot = pipe.score(X_oot)\n"
         "\n"
         "metrics = classification_metrics(y_oot, p_oot, \"scorecard (OOT)\")\n"
         "print(f\"AUC  : {metrics['auc']:.4f}\")\n"
         "print(f\"Gini : {metrics['gini']:.4f}\")\n"
         "print(f\"KS   : {metrics['ks']:.4f}\")"),
    code("good, bad = scores_oot[y_oot == 0], scores_oot[y_oot == 1]\n"
         "plot_score_distribution(good, bad, title=\"Score distribution - OOT\")\n"
         "plt.show()"),
    md("**Decision bands** (from `config.yaml`): score >= 560 -> APPROVE, "
       "500-559 -> REVIEW, < 500 -> DECLINE."),
])

NB04 = nb([
    md("# 04 - XGBoost challenger + PSI monitoring\n\n"
       "A production scorecard is always shadowed by a challenger model, and the "
       "score distribution is monitored with the Population Stability Index."),
    md("## Champion vs challenger"),
    code(HEADER + "\n"
         "from sklearn.model_selection import train_test_split\n"
         "from src.pipeline import CreditScorecardPipeline\n"
         "from src.challenger import ChallengerModel, compare_models, prepare_matrix\n"
         "from src.evaluation import plot_roc\n"
         "\n"
         "train_df, oot_df = train_test_split(\n"
         "    df.drop(columns=[ID_COL]), test_size=0.20,\n"
         "    stratify=df[TARGET], random_state=42)\n"
         "\n"
         "pipe = CreditScorecardPipeline(\n"
         "    binner_kwargs=CFG[\"binning\"], scorecard_kwargs=CFG[\"scorecard\"],\n"
         "    min_iv=CFG[\"selection\"][\"min_iv\"], max_corr=CFG[\"selection\"][\"max_correlation\"])\n"
         "pipe.fit(train_df.drop(columns=[TARGET]), train_df[TARGET])\n"
         "\n"
         "Xt_train, yt_train, [Xt_oot], cols = prepare_matrix(train_df, oot_df, target=TARGET, id_col=ID_COL)\n"
         "challenger = ChallengerModel(CFG[\"challenger\"]).fit(Xt_train, yt_train)\n"
         "\n"
         "p_champion = pipe.predict_proba(oot_df.drop(columns=[TARGET]))\n"
         "p_challenger = challenger.predict_proba(Xt_oot)\n"
         "compare_models(oot_df[TARGET], {\"champion scorecard\": p_champion,\n"
         "                                \"challenger xgboost\": p_challenger})"),
    code("plot_roc(oot_df[TARGET], {\"scorecard\": p_champion, \"xgboost\": p_challenger})\n"
         "plt.show()"),
    code("challenger.feature_importance(cols, top=15)"),
    md("**Trade-off:** XGBoost buys some AUC, the scorecard keeps full "
       "explainability + points. In regulated lending the champion usually stays."),
    md("## PSI - is the population drifting?"),
    code("from src.psi import psi, psi_status, psi_table\n"
         "\n"
         "scores_train = pipe.score(train_df.drop(columns=[TARGET]))\n"
         "scores_oot = pipe.score(oot_df.drop(columns=[TARGET]))\n"
         "\n"
         "v = psi(scores_train, scores_oot)\n"
         "print(f\"score PSI (train vs OOT): {v:.4f} -> {psi_status(v)}\")\n"
         "psi_table(scores_train, scores_oot)"),
    md("PSI thresholds: stable < 0.10, warning 0.10-0.25, action >= 0.25. "
       "Home Credit has no time dimension, so the random OOT holdout acts as a "
       "monitoring *proxy* - in production you would score fresh monthly vintages."),
])

OUT = {
    "01_EDA.ipynb": NB01,
    "02_binning_woe_iv.ipynb": NB02,
    "03_scorecard_model.ipynb": NB03,
    "04_challenger_psi.ipynb": NB04,
}


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, notebook in OUT.items():
        path = NB_DIR / name
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
