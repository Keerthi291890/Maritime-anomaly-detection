
"""Consolidate Person B AI outputs for Person C integration."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("ai/outputs")
MODELS = {"A", "B", "C", "D"}


def read_file(filename):
    path = OUT / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_parquet(path)


def check_unique(df, columns, name):
    duplicates = df.duplicated(columns).sum()
    if duplicates:
        raise ValueError(f"{name}: found {duplicates} duplicate rows for {columns}")


def main():
    # Load the four completed AI pipeline outputs.
    features = read_file("vessel_features.parquet")
    tier1 = read_file("tier1_rule_results.parquet")
    tier2 = read_file("tier2_isolation_forest_results.parquet")
    tier3 = read_file("tier3_autoencoder_results.parquet")

    # Validate source keys.
    for name, df in [
        ("Features", features),
        ("Tier 1", tier1),
    ]:
        if "vessel_id" not in df.columns:
            raise ValueError(f"{name}: vessel_id column missing")
        check_unique(df, ["vessel_id"], name)

    for name, df in [("Tier 2", tier2), ("Tier 3", tier3)]:
        if not {"vessel_id", "model"}.issubset(df.columns):
            raise ValueError(f"{name}: vessel_id or model column missing")
        check_unique(df, ["vessel_id", "model"], name)

        if set(df["model"].unique()) != MODELS:
            raise ValueError(f"{name}: expected models A, B, C and D")

    # Keep the original engineered features and attach Tier 1 evidence.
    result = features.merge(
        tier1,
        on="vessel_id",
        how="left",
        validate="one_to_one",
    )

    # Attach Tier 2 scores and flags.
    tier2 = tier2.rename(columns={
        "anomaly_score": "iforest_anomaly_score",
        "rank": "iforest_rank",
    })

    result = result.merge(
        tier2,
        on="vessel_id",
        how="inner",
        validate="one_to_many",
    )

    # Attach Tier 3 reconstruction errors and flags.
    tier3 = tier3.rename(columns={
        "anomaly_score": "autoencoder_reconstruction_error",
        "rank": "autoencoder_rank",
        "anomaly_label": "autoencoder_label",
    })

    result = result.merge(
        tier3,
        on=["vessel_id", "model"],
        how="inner",
        validate="one_to_one",
    )

    # Integrity checks.
    expected_rows = len(features) * len(MODELS)

    if len(result) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, found {len(result)}"
        )

    if result["tier1_screening_level"].isna().any():
        raise ValueError("Missing Tier 1 screening results")

    if result[["iforest_anomaly_score",
               "autoencoder_reconstruction_error"]].isna().any().any():
        raise ValueError("Missing Tier 2 or Tier 3 anomaly scores")

    if not np.isfinite(result["iforest_anomaly_score"]).all():
        raise ValueError("Invalid Isolation Forest scores")

    if not np.isfinite(result["autoencoder_reconstruction_error"]).all():
        raise ValueError("Invalid Autoencoder reconstruction errors")

    check_unique(result, ["vessel_id", "model"], "Consolidated output")

    for model in sorted(MODELS):
        count = result.loc[result["model"] == model, "vessel_id"].nunique()
        if count != len(features):
            raise ValueError(
                f"Model {model}: expected {len(features)} vessels, found {count}"
            )

    # Sort for easier downstream use.
    result = result.sort_values(
        ["model", "iforest_rank"]
    ).reset_index(drop=True)

    output_path = OUT / "ai_vessel_anomaly_results.parquet"
    result.to_parquet(output_path, index=False)

    print("Consolidation successful.")
    print("Output:", output_path)
    print("Shape:", result.shape)
    print("Models:", sorted(result["model"].unique()))
    print("Rows per model:")
    print(result.groupby("model").size().to_string())
    print("Unique vessel-model pairs:", result[["vessel_id", "model"]].drop_duplicates().shape[0])
    print("Columns:", len(result.columns))
    print("PASS: all source outputs consolidated and validated.")


if __name__ == "__main__":
    main()
