import math
import pandas as pd

INPUT = "ai/outputs/ai_vessel_anomaly_results.parquet"
OUTPUT = "ai/outputs/rule_ml_consistency.csv"

df = pd.read_parquet(INPUT)
results = []

for model in ["A", "B", "C", "D"]:
    g = df[df["model"] == model].copy()
    n = len(g)
    k = math.ceil(n * 0.05)

    print(f"\n{'='*55}\nMODEL {model} | Vessels: {n} | Top 5%: {k}")

    for method, flag_col, rank_col in [
        ("Isolation Forest", "iforest_flag", "iforest_rank"),
        ("Autoencoder", "autoencoder_flag", "autoencoder_rank")
    ]:
        print(f"\n{method}")
        print(pd.crosstab(
            g["tier1_screening_level"],
            g[flag_col],
            margins=True
        ))

        top = g[rank_col] <= k

        for level in ["no_rule_triggered", "single_indicator",
                      "multiple_indicators"]:
            subset = g[g["tier1_screening_level"] == level]
            flagged = int(subset[flag_col].sum())
            top_count = int((subset[rank_col] <= k).sum())

            results.append({
                "model": model,
                "method": method,
                "tier1_level": level,
                "vessels": len(subset),
                "ml_flagged": flagged,
                "ml_flagged_pct": round(100 * flagged / len(subset), 2),
                "top_5_percent_count": top_count,
                "top_5_percent_pct": round(100 * top_count / len(subset), 2)
            })

out = pd.DataFrame(results)
out.to_csv(OUTPUT, index=False)

print(f"\nSaved: {OUTPUT}")
print(out.to_string(index=False))
