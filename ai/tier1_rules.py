"""Tier 1 deterministic screening rules for Person B.

Run from the repository root:
    python -m ai.tier1_rules

This is a transparent screening baseline, not a legal determination or a
ground-truth classifier. Thresholds are provisional and must be reported as such.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("ai/outputs/vessel_features.parquet")
OUTPUT_DIR = Path("ai/outputs")

# Provisional screening thresholds (hours), not validated anomaly boundaries.
GAP_DURATION_THRESHOLD_HOURS = 72.0
LOITER_DURATION_THRESHOLD_HOURS = 72.0

REQUIRED_COLUMNS = {
    "vessel_id",
    "gap_duration_hours_max",
    "loiter_time_hours_max",
    "gap_event_count",
    "loiter_event_count",
    "interaction_sar_during_gap_count",
    "interaction_sar_during_loiter_count",
}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric series; missing/uncomputable values remain NaN."""
    return pd.to_numeric(frame[column], errors="coerce")


def apply_tier1_rules(
    features: pd.DataFrame,
    gap_threshold_hours: float = GAP_DURATION_THRESHOLD_HOURS,
    loiter_threshold_hours: float = LOITER_DURATION_THRESHOLD_HOURS,
) -> pd.DataFrame:
    """Apply four interpretable rules and return one result row per vessel."""
    missing = sorted(REQUIRED_COLUMNS.difference(features.columns))
    if missing:
        raise ValueError(f"Feature table is missing required columns: {missing}")
    if gap_threshold_hours <= 0 or loiter_threshold_hours <= 0:
        raise ValueError("Duration thresholds must be positive.")

    result = pd.DataFrame({"vessel_id": features["vessel_id"].astype("string")})

    gap_duration = _numeric(features, "gap_duration_hours_max")
    loiter_duration = _numeric(features, "loiter_time_hours_max")
    gap_count = _numeric(features, "gap_event_count").fillna(0)
    loiter_count = _numeric(features, "loiter_event_count").fillna(0)
    sar_during_gap = _numeric(features, "interaction_sar_during_gap_count").fillna(0)
    sar_during_loiter = _numeric(features, "interaction_sar_during_loiter_count").fillna(0)

    # R1: a GFW gap event with a maximum reported duration >= threshold.
    result["rule_prolonged_gap"] = (
        (gap_count > 0) & (gap_duration >= gap_threshold_hours)
    )

    # R2: a GFW loitering event with a maximum reported duration >= threshold.
    # Loitering itself is not suspicious; this flags duration for review only.
    result["rule_extended_loitering"] = (
        (loiter_count > 0) & (loiter_duration >= loiter_threshold_hours)
    )

    # R3: gap and loiter events both occur for this vessel in the study window.
    # This is annual co-occurrence, NOT proof that the events were simultaneous.
    result["rule_gap_loiter_copresence"] = (gap_count > 0) & (loiter_count > 0)

    # R4: SAR records are explicitly dated within a gap or loiter event.
    result["rule_sar_during_event"] = (
        (sar_during_gap > 0) | (sar_during_loiter > 0)
    )

    rule_columns = [
        "rule_prolonged_gap",
        "rule_extended_loitering",
        "rule_gap_loiter_copresence",
        "rule_sar_during_event",
    ]
    result[rule_columns] = result[rule_columns].astype(bool)
    result["tier1_rule_count"] = result[rule_columns].sum(axis=1).astype("int8")

    # This is a count of triggered rules, NOT a calibrated probability.
    result["tier1_screening_level"] = np.select(
        [result["tier1_rule_count"] >= 2, result["tier1_rule_count"] == 1],
        ["multiple_indicators", "single_indicator"],
        default="no_rule_triggered",
    )

    # Human-readable evidence for the downstream evidence panel.
    explanations = []
    for row in result[rule_columns].itertuples(index=False, name=None):
        triggered = [name for name, active in zip(rule_columns, row) if active]
        explanations.append("; ".join(triggered) if triggered else "No Tier 1 rule triggered")
    result["tier1_evidence"] = explanations

    return result


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input not found: {INPUT_PATH}. Run feature engineering first."
        )

    features = pd.read_parquet(INPUT_PATH)
    results = apply_tier1_rules(features)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = OUTPUT_DIR / "tier1_rule_results.parquet"
    csv_path = OUTPUT_DIR / "tier1_rule_summary.csv"
    results.to_parquet(parquet_path, index=False)

    summary = (
        results["tier1_screening_level"]
        .value_counts()
        .rename_axis("screening_level")
        .reset_index(name="vessel_count")
    )
    summary.to_csv(csv_path, index=False)

    print(f"Input vessels: {len(features):,}")
    print(f"Output vessels: {len(results):,}")
    print(f"Rules: {len([c for c in results if c.startswith('rule_')])}")
    print("\nScreening summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved: {parquet_path}")
    print(f"Saved: {csv_path}")
    print("\nNote: rule count is not a probability or a validated anomaly label.")


if __name__ == "__main__":
    main()
