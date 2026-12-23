"""End-to-end training run on the Home Credit Default Risk data.

Steps
-----
1. Load + clean ``application_train.csv``
2. Train/OOT split (random stratified - Home Credit has no time column,
   the holdout serves as an out-of-time *proxy* for monitoring demos)
3. Fit the WOE/IV scorecard pipeline (champion)
4. Fit the XGBoost challenger
5. Champion vs challenger metrics on OOT
6. PSI report: train vs OOT score distribution
7. Persist model artifacts and reports

Usage:
    python scripts/run_pipeline.py [--config config/config.yaml]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, REPORTS_DIR, RAW_DIR, load_config  # noqa: E402
from src.preprocessing import drop_high_missing, load_application, replace_anomalies  # noqa: E402
from src.pipeline import CreditScorecardPipeline  # noqa: E402
from src.challenger import ChallengerModel, compare_models, prepare_matrix  # noqa: E402
from src.evaluation import (  # noqa: E402
    classification_metrics,
    plot_iv_ranking,
    plot_roc,
    plot_score_distribution,
    plot_woe_trend,
)
from src.psi import psi, psi_status, psi_table  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    args = parser.parse_args()
    cfg = load_config(Path(args.config))

    target = cfg["data"]["target"]
    id_col = cfg["data"]["id_column"]

    raw_path = RAW_DIR / "application_train.csv"
    if not raw_path.exists():
        print(f"Data not found at {raw_path}")
        print("Run `python scripts/download_data.py` first (see data/README.md).")
        return 1

    # ------------------------------------------------------------------ data
    print("=" * 70)
    print("STEP 1/5  Loading data")
    df = load_application(raw_path)
    df = replace_anomalies(df, cfg["preprocessing"]["anomaly_values"])
    df = drop_high_missing(df, cfg["preprocessing"]["missing_threshold"],
                           keep=(target, id_col))
    print(f"After cleaning: {df.shape[0]:,} rows x {df.shape[1]} columns")

    feature_df = df.drop(columns=[id_col])
    train_df, oot_df = train_test_split(
        feature_df, test_size=0.20, stratify=feature_df[target], random_state=42
    )
    print(f"Train: {train_df.shape[0]:,} rows | OOT holdout: {oot_df.shape[0]:,} rows "
          f"| bad rate {train_df[target].mean():.3%} / {oot_df[target].mean():.3%}")

    X_train_raw = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_oot_raw = oot_df.drop(columns=[target])
    y_oot = oot_df[target]

    # ------------------------------------------------------------- scorecard
    print("=" * 70)
    print("STEP 2/5  Fitting WOE/IV scorecard (champion)")
    pipeline = CreditScorecardPipeline(
        binner_kwargs=cfg["binning"],
        scorecard_kwargs=cfg["scorecard"],
        min_iv=cfg["selection"]["min_iv"],
        max_corr=cfg["selection"]["max_correlation"],
    )
    pipeline.fit(X_train_raw, y_train)
    print(f"Binned features: {len(pipeline.binner_.feature_names_)}")
    print(f"Selected features: {len(pipeline.selected_features_)}")
    print("Dropped during refinement:", pipeline.scorecard_.dropped_)

    p_train = pipeline.predict_proba(X_train_raw)
    scores_train = pipeline.score(X_train_raw)
    p_oot = pipeline.predict_proba(X_oot_raw)
    scores_oot = pipeline.score(X_oot_raw)

    m_train = classification_metrics(y_train, p_train, "scorecard (train)")
    m_oot = classification_metrics(y_oot, p_oot, "scorecard (OOT)")
    print(m_train)
    print(m_oot)

    # ------------------------------------------------------------- challenger
    print("=" * 70)
    print("STEP 3/5  Fitting XGBoost challenger")
    Xt_train, yt_train, [Xt_oot], dummy_cols = prepare_matrix(
        train_df, oot_df, target=target, id_col=id_col
    )
    challenger = ChallengerModel(cfg["challenger"]).fit(
        Xt_train, yt_train,
        early_stopping_rounds=cfg["challenger"]["early_stopping_rounds"],
    )
    p_oot_xgb = challenger.predict_proba(Xt_oot)
    m_xgb = classification_metrics(y_oot, p_oot_xgb, "xgboost challenger (OOT)")
    print(m_xgb)

    comparison = compare_models(y_oot, {
        "champion scorecard": p_oot,
        "challenger xgboost": p_oot_xgb,
    })
    print(comparison)

    # ------------------------------------------------------------------ PSI
    print("=" * 70)
    print("STEP 4/5  PSI monitoring (train vs OOT score distribution)")
    psi_score = psi(scores_train, scores_oot, bins=10)
    print(f"Score PSI: {psi_score:.4f} -> {psi_status(psi_score)}")

    top_feats = pipeline.selected_features_[:10]
    psi_rows = []
    for feat in top_feats:
        v = psi(
            pipeline.binner_.transform(X_train_raw[[feat]])[feat],
            pipeline.binner_.transform(X_oot_raw[[feat]])[feat],
        )
        psi_rows.append({"feature": feat, "psi": v, "status": psi_status(v)})
    psi_df = pd.DataFrame(psi_rows)
    print(psi_df.round(4).to_string(index=False))

    # ------------------------------------------------------------- artifacts
    print("=" * 70)
    print("STEP 5/5  Saving artifacts and reports")
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    pipeline.save(MODELS_DIR / "scorecard_pipeline.pkl")
    challenger.model_.save_model(MODELS_DIR / "challenger_xgboost.json")
    np.save(REPORTS_DIR / "baseline_scores.npy", scores_train)

    pipeline.scorecard_.points_table(pipeline.binner_).to_csv(
        REPORTS_DIR / "scorecard_points.csv", index=False
    )
    pipeline.binner_.iv_ranking().to_csv(REPORTS_DIR / "iv_ranking.csv", index=False)
    psi_table(scores_train, scores_oot).to_csv(REPORTS_DIR / "psi_score_bins.csv", index=False)
    psi_df.to_csv(REPORTS_DIR / "psi_features.csv", index=False)
    comparison.reset_index().to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    good = scores_oot[y_oot == 0]
    bad = scores_oot[y_oot == 1]
    plot_roc(y_oot, {"champion scorecard": p_oot, "challenger xgboost": p_oot_xgb},
             path=REPORTS_DIR / "roc_oot.png")
    plot_score_distribution(good, bad, path=REPORTS_DIR / "score_distribution_oot.png")
    plot_iv_ranking(pipeline.binner_.iv_ranking(), path=REPORTS_DIR / "iv_ranking.png")
    plot_woe_trend(pipeline.binner_, top_feats[:6],
                   path=REPORTS_DIR / "woe_trends.png")

    print("\nArtifacts:")
    for f in sorted(MODELS_DIR.glob("*")) + sorted(REPORTS_DIR.glob("*")):
        print("  -", f.relative_to(PROJECT_ROOT))
    print("=" * 70)
    print("Pipeline finished. Start the API with: uvicorn api.main:app --reload")
    return 0


if __name__ == "__main__":
    sys.exit(main())
