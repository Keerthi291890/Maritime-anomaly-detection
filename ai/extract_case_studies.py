import pandas as pd

INPUT = "ai/outputs/ai_vessel_anomaly_results.parquet"
OUTPUT = "ai/outputs/model_d_case_studies.csv"

df = pd.read_parquet(INPUT)
d = df[df["model"] == "D"].copy()

evidence_columns = [
    "vessel_id",
    "tier1_screening_level",
    "tier1_rule_count",
    "tier1_evidence",
    "gap_event_count",
    "gap_duration_hours_max",
    "loiter_event_count",
    "loiter_time_hours_max",
    "sar_same_id_record_count",
    "sar_unmatched_same_id_count",
    "interaction_sar_during_gap_count",
    "interaction_sar_during_loiter_count",
    "fishing_event_count",
    "encounter_event_count"
]

results = []

for method, rank_col, score_col, flag_col in [
    ("Isolation Forest", "iforest_rank",
     "iforest_anomaly_score", "iforest_flag"),
    ("Autoencoder", "autoencoder_rank",
     "autoencoder_reconstruction_error", "autoencoder_flag")
]:
    top = d.nsmallest(10, rank_col)

    for _, row in top.iterrows():
        record = {
            "method": method,
            "model": "D",
            "rank": row[rank_col],
            "anomaly_score": row[score_col],
            "ml_flag": row[flag_col]
        }
        record.update({c: row[c] for c in evidence_columns})
        results.append(record)

out = pd.DataFrame(results)
out.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)
print("Rows:", len(out))
print("\nTop candidates:")
print(out[[
    "method", "rank", "vessel_id",
    "tier1_screening_level", "tier1_rule_count",
    "gap_duration_hours_max", "loiter_time_hours_max",
    "sar_same_id_record_count"
]].to_string(index=False))
