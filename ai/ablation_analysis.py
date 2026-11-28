
"""Descriptive A-D modality ablation analysis on unlabeled GFW vessel data."""

from itertools import combinations
from pathlib import Path
import math

import numpy as np
import pandas as pd

from ai.features.feature_registry import model_features

OUT = Path("ai/outputs")
K_MODELS = ["A", "B", "C", "D"]


def load_results(filename, score_name):
    df = pd.read_parquet(OUT / filename)
    required = {"vessel_id", "model", "anomaly_score", "rank"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{filename}: missing columns {sorted(missing)}")

    if df.duplicated(["vessel_id", "model"]).any():
        raise ValueError(f"{filename}: duplicate vessel-model rows")

    if not np.isfinite(df["anomaly_score"]).all():
        raise ValueError(f"{filename}: non-finite anomaly scores")

    if not set(df["model"].unique()).issubset(K_MODELS):
        raise ValueError(f"{filename}: unexpected model names")

    return df[["vessel_id", "model", "anomaly_score", "rank"]].rename(
        columns={
            "anomaly_score": score_name,
            "rank": f"{score_name}_rank",
        }
    )


def top_ids(df, rank_column, k):
    return set(df.nsmallest(k, rank_column)["vessel_id"])


def compare_pair(df, model_1, model_2, rank_column, algorithm):
    left = df[df.model == model_1].set_index("vessel_id")
    right = df[df.model == model_2].set_index("vessel_id")

    common = left.index.intersection(right.index)
    if len(common) != len(left) or len(common) != len(right):
        raise ValueError(f"{algorithm}: vessel sets differ for {model_1}/{model_2}")

    r1 = left.loc[common, rank_column].rank()
    r2 = right.loc[common, rank_column].rank()
    correlation = r1.corr(r2, method="pearson")

    k = math.ceil(len(common) * 0.05)
    top1 = top_ids(left.reset_index(), rank_column, k)
    top2 = top_ids(right.reset_index(), rank_column, k)

    intersection = len(top1 & top2)
    union = len(top1 | top2)

    return {
        "algorithm": algorithm,
        "comparison": f"{model_1}-{model_2}",
        "vessels": len(common),
        "top_5_percent_k": k,
        "top_5_percent_overlap": intersection,
        "top_5_percent_jaccard": intersection / union if union else 0,
        "spearman_rank_correlation": correlation,
    }


def main():
    iforest = load_results(
        "tier2_isolation_forest_results.parquet", "iforest_score"
    )
    autoencoder = load_results(
        "tier3_autoencoder_results.parquet", "autoencoder_score"
    )

    rows = []

    # Compare A-B, B-C, and C-D within each algorithm.
    for algorithm, data, rank_col in [
        ("IsolationForest", iforest, "iforest_score_rank"),
        ("Autoencoder", autoencoder, "autoencoder_score_rank"),
    ]:
        for m1, m2 in combinations(K_MODELS, 2):
            rows.append(compare_pair(data, m1, m2, rank_col, algorithm))

    pd.DataFrame(rows).to_csv(OUT / "ablation_modality_comparison.csv", index=False)

    # Compare Isolation Forest and Autoencoder within each modality.
    agreement = []
    for model in K_MODELS:
        merged = iforest[iforest.model == model].merge(
            autoencoder[autoencoder.model == model],
            on=["vessel_id", "model"],
            validate="one_to_one",
        )

        if len(merged) != 17133:
            raise ValueError(f"Model {model}: expected 17133 joined vessels")

        k = math.ceil(len(merged) * 0.05)
        top_if = top_ids(merged, "iforest_score_rank", k)
        top_ae = top_ids(merged, "autoencoder_score_rank", k)
        overlap = len(top_if & top_ae)

        agreement.append({
            "model": model,
            "vessels": len(merged),
            "features": len(model_features(model)),
            "top_5_percent_k": k,
            "iforest_autoencoder_overlap": overlap,
            "jaccard": overlap / len(top_if | top_ae),
            "spearman_rank_correlation": (
                merged["iforest_score_rank"].rank().corr(
                    merged["autoencoder_score_rank"].rank()
                )
            ),
        })

    pd.DataFrame(agreement).to_csv(
        OUT / "ablation_algorithm_agreement.csv", index=False
    )

    # Feature-count reference table.
    pd.DataFrame([
        {"model": m, "features": len(model_features(m))}
        for m in K_MODELS
    ]).to_csv(OUT / "ablation_feature_counts.csv", index=False)

    print("A-D ablation analysis completed.")
    print("Saved:")
    print(" - ai/outputs/ablation_modality_comparison.csv")
    print(" - ai/outputs/ablation_algorithm_agreement.csv")
    print(" - ai/outputs/ablation_feature_counts.csv")


if __name__ == "__main__":
    main()
