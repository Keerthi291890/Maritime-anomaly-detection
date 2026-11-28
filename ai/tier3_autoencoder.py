"""
Person B - Tier 3: Tabular Autoencoder anomaly ranking.

Runs one independent autoencoder for each ablation group A-D. Each vessel receives
an out-of-fold reconstruction-error score: the model that scores a vessel was not
trained on that vessel. Higher scores indicate poorer reconstruction (more unusual
relative to the learned feature distribution); they are not probabilities or labels
of illegal activity.

Inputs:
    ai/outputs/vessel_features.parquet
    ai.features.feature_registry.model_features

Outputs:
    ai/outputs/tier3_autoencoder_results.parquet
    ai/outputs/tier3_autoencoder_summary.json

Expected result columns:
    vessel_id, model, anomaly_score, anomaly_label, rank

Dependencies: numpy, pandas, pyarrow, scikit-learn.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ai.config import OUTPUT
from ai.features.feature_registry import model_features


INPUT_PATH = OUTPUT / "vessel_features.parquet"
RESULTS_PATH = OUTPUT / "tier3_autoencoder_results.parquet"
SUMMARY_PATH = OUTPUT / "tier3_autoencoder_summary.json"

RANDOM_STATE = 42
N_SPLITS = 5
HIDDEN_LAYER_SIZES = (32, 8, 32)
MAX_ITER = 1000
EARLY_STOPPING = True
TOP_FRACTION = 0.05  # descriptive top-5% ranking label only


def _prepare_fold(train_frame: pd.DataFrame, score_frame: pd.DataFrame):
    """Fit imputation/scaling on training rows only; transform both partitions."""
    train = train_frame.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    score = score_frame.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )

    # Drop features that are entirely missing in this fold's training partition.
    usable = train.columns[train.notna().any(axis=0)].tolist()
    if not usable:
        raise ValueError("No usable numeric features remain in the training fold.")

    train = train[usable]
    score = score[usable]

    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(train)
    x_score = imputer.transform(score)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_score = scaler.transform(x_score)

    # Keep the network numerically stable if a rare extreme value is present.
    x_train = np.clip(x_train, -10.0, 10.0)
    x_score = np.clip(x_score, -10.0, 10.0)
    return x_train.astype(np.float32), x_score.astype(np.float32), usable


def _oof_reconstruction_scores(frame: pd.DataFrame, feature_names: list[str],
                               seed: int) -> tuple[np.ndarray, list[int]]:
    """Generate out-of-fold MSE scores so every row is scored out-of-sample."""
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(
            f"Feature table is missing {len(missing)} registered features: "
            f"{missing[:8]}"
        )

    x = frame[feature_names].copy()
    scores = np.full(len(frame), np.nan, dtype=np.float64)
    fold_feature_counts: list[int] = []

    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (train_idx, score_idx) in enumerate(splitter.split(x), start=1):
        x_train, x_score, usable = _prepare_fold(
            x.iloc[train_idx], x.iloc[score_idx]
        )
        fold_feature_counts.append(len(usable))

        model = MLPRegressor(
            hidden_layer_sizes=HIDDEN_LAYER_SIZES,
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=MAX_ITER,
            early_stopping=EARLY_STOPPING,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=seed + fold,
            tol=1e-4,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=UserWarning, message=".*does not have valid feature names.*"
            )
            model.fit(x_train, x_train)
            reconstructed = model.predict(x_score)

        fold_mse = np.mean(
            np.square(x_score - reconstructed), axis=1, dtype=np.float64
        )
        scores[score_idx] = fold_mse

        print(
            f"  Fold {fold}/{N_SPLITS}: train={len(train_idx):,}, "
            f"scored={len(score_idx):,}, features={len(usable)}, "
            f"iterations={model.n_iter_}"
        )

    if not np.isfinite(scores).all():
        raise RuntimeError("Autoencoder produced missing or non-finite scores.")
    return scores, fold_feature_counts


def run() -> pd.DataFrame:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Feature table not found: {INPUT_PATH}\n"
            "Run the completed feature-engineering stage first."
        )

    frame = pd.read_parquet(INPUT_PATH)
    if "vessel_id" not in frame.columns:
        raise ValueError("Feature table must contain vessel_id.")
    if frame["vessel_id"].isna().any():
        raise ValueError("Feature table contains missing vessel_id values.")
    if frame["vessel_id"].duplicated().any():
        raise ValueError("Feature table must contain exactly one row per vessel.")

    all_results = []
    summary = {
        "model_family": "tabular_autoencoder",
        "score_definition": "out-of-fold mean squared reconstruction error",
        "interpretation": (
            "Higher scores indicate poorer reconstruction relative to the "
            "training-fold feature distribution; scores are not probabilities "
            "or ground-truth anomaly labels."
        ),
        "n_vessels": int(len(frame)),
        "n_splits": N_SPLITS,
        "hidden_layer_sizes": list(HIDDEN_LAYER_SIZES),
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "top_fraction_label": TOP_FRACTION,
        "models": {},
    }

    for model_name in ("A", "B", "C", "D"):
        features = model_features(model_name)
        print(
            f"\nModel {model_name}: {len(features)} registered features | "
            f"{len(frame):,} vessels"
        )

        scores, fold_feature_counts = _oof_reconstruction_scores(
            frame, features, RANDOM_STATE
        )

        result = pd.DataFrame({
            "vessel_id": frame["vessel_id"].astype(str).to_numpy(),
            "model": model_name,
            "anomaly_score": scores,
        })
        result["rank"] = result["anomaly_score"].rank(
            ascending=False, method="first"
        ).astype("int64")

        # This is a ranking bucket, not a supervised classification.
        cutoff_rank = max(1, int(np.ceil(len(result) * TOP_FRACTION)))
        result["anomaly_label"] = np.where(
            result["rank"] <= cutoff_rank, "top_5_percent", "other"
        )
        result["autoencoder_flag"] = result["rank"] <= cutoff_rank

        all_results.append(result)
        summary["models"][model_name] = {
            "registered_feature_count": len(features),
            "fold_feature_counts": fold_feature_counts,
            "vessels_scored": int(len(result)),
            "top_5_percent_count": int(result["autoencoder_flag"].sum()),
            "score_min": float(scores.min()),
            "score_median": float(np.median(scores)),
            "score_mean": float(scores.mean()),
            "score_max": float(scores.max()),
        }
        print(
            f"  Scored: {len(result):,} | "
            f"top 5%: {int(result['autoencoder_flag'].sum()):,} | "
            f"score range: {scores.min():.6f}–{scores.max():.6f}"
        )

    output = pd.concat(all_results, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output.to_parquet(RESULTS_PATH, index=False)

    summary["total_result_rows"] = int(len(output))
    summary["output_columns"] = output.columns.tolist()
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved: {RESULTS_PATH}")
    print(f"Saved: {SUMMARY_PATH}")
    print(
        "\nNote: these are unsupervised reconstruction-error rankings, "
        "not accuracy measurements or illegal-activity predictions."
    )
    return output


if __name__ == "__main__":
    run()
