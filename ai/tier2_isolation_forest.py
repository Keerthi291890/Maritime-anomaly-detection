"""Tier 2 Isolation Forest for vessel-level maritime anomaly screening.

Run from the repository root:
    python -m ai.tier2_isolation_forest

Fits separate unsupervised models for ablations A, B, C and D.
No ground-truth labels are used. Higher anomaly_score means more unusual.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ai.features import feature_registry as reg


INPUT_PATH = Path("ai/outputs/vessel_features.parquet")
OUTPUT_DIR = Path("ai/outputs")
RANDOM_STATE = 42
N_ESTIMATORS = 300
CONTAMINATION = "auto"


def prepare_matrix(frame: pd.DataFrame, feature_names: list[str]):
    """Numeric conversion, log1p compression, and deterministic median imputation."""
    absent = [name for name in feature_names if name not in frame.columns]
    if absent:
        raise ValueError(f"Feature table is missing registered features: {absent}")

    x = frame[feature_names].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)

    # All registered features are counts, durations, distances, rates, or
    # non-negative presence summaries. log1p reduces the influence of heavy tails.
    negative_columns = [c for c in x.columns if (x[c].dropna() < 0).any()]
    if negative_columns:
        raise ValueError(f"Negative values found; log1p is unsafe for: {negative_columns}")
    x = np.log1p(x)

    # Median imputation is fitted on this same unlabeled GFW case-study table.
    # Entirely missing columns are set to zero after transformation.
    medians = x.median(axis=0).fillna(0.0)
    x = x.fillna(medians).fillna(0.0)

    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values remain after imputation.")
    return x.astype("float64"), medians


def fit_one_ablation(frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    features = reg.model_features(model_name)
    x, _ = prepare_matrix(frame, features)

    detector = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    detector.fit(x)

    # sklearn score_samples: lower = more anomalous. Negate for intuitive ranking.
    scores = -detector.score_samples(x)
    predictions = detector.predict(x)  # -1 = outlier, +1 = inlier

    result = pd.DataFrame({
        "vessel_id": frame["vessel_id"].astype("string"),
        "model": model_name,
        "anomaly_score": scores,
        "iforest_flag": predictions == -1,
        "iforest_label": np.where(predictions == -1, "flagged_for_review", "not_flagged"),
    })
    result["rank"] = result["anomaly_score"].rank(method="first", ascending=False).astype("int32")
    return result


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Feature table not found: {INPUT_PATH}")

    frame = pd.read_parquet(INPUT_PATH)
    if "vessel_id" not in frame:
        raise ValueError("Feature table must contain vessel_id.")
    if frame["vessel_id"].isna().any() or frame["vessel_id"].duplicated().any():
        raise ValueError("vessel_id must be non-null and unique.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    summary = {}

    for model_name in ("A", "B", "C", "D"):
        result = fit_one_ablation(frame, model_name)
        all_results.append(result)
        summary[model_name] = {
            "feature_count": len(reg.model_features(model_name)),
            "vessel_count": len(result),
            "flagged_count": int(result["iforest_flag"].sum()),
            "top_10_vessel_ids": result.nsmallest(10, "rank")["vessel_id"].tolist(),
        }
        print(
            f"Model {model_name}: {len(reg.model_features(model_name))} features | "
            f"{len(result):,} vessels | "
            f"{int(result['iforest_flag'].sum()):,} flagged"
        )

    combined = pd.concat(all_results, ignore_index=True)
    output_path = OUTPUT_DIR / "tier2_isolation_forest_results.parquet"
    summary_path = OUTPUT_DIR / "tier2_isolation_forest_summary.json"
    combined.to_parquet(output_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved: {output_path}")
    print(f"Saved: {summary_path}")
    print("Note: unsupervised anomaly rankings, not accuracy or illegal-activity predictions.")


if __name__ == "__main__":
    main()
