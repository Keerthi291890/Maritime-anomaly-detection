
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
PLOTS = OUT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


# Load existing evaluation outputs
ablation = pd.read_csv(OUT / "ablation_modality_comparison.csv")
agreement = pd.read_csv(OUT / "ablation_algorithm_agreement.csv")
consistency = pd.read_csv(OUT / "rule_ml_consistency.csv")
cases = pd.read_csv(OUT / "model_d_case_studies.csv")


# 1 and 2: A-D rank-correlation heatmaps
for algorithm, filename, title in [
    ("Isolation Forest", "iforest_rank_correlation.png",
     "Isolation Forest: A-D Rank Correlation"),
    ("Autoencoder", "autoencoder_rank_correlation.png",
     "Autoencoder: A-D Rank Correlation"),
]:
    data = ablation[ablation["algorithm"] == algorithm]

    # Build a symmetric matrix from the pairwise comparisons

    # Build a symmetric matrix from the pairwise comparisons
    models = ["A", "B", "C", "D"]
    matrix = pd.DataFrame(np.eye(4), index=models, columns=models)

    for _, row in data.iterrows():
        left, right = row["comparison"].split("-")
        value = row["spearman_rank_correlation"]
        matrix.loc[left, right] = value
        matrix.loc[right, left] = value

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix.values, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), models)
    ax.set_yticks(range(4), models)
    ax.set_title(title)
    ax.set_xlabel("Modality configuration")
    ax.set_ylabel("Modality configuration")

    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{matrix.iloc[i, j]:.3f}",
                    ha="center", va="center")

    fig.colorbar(image, ax=ax, label="Spearman correlation")
    save_plot(filename)


# 3: Top-5% candidate overlap
fig, ax = plt.subplots(figsize=(10, 6))
overlap = ablation.pivot(
    index="comparison",
    columns="algorithm",
    values="top_5_percent_overlap"
)
overlap.plot(kind="bar", ax=ax)
ax.set_title("Top-5% Candidate Overlap Across A-D Configurations")
ax.set_xlabel("Modality comparison")
ax.set_ylabel("Number of shared candidates")
ax.legend(title="Algorithm")
ax.tick_params(axis="x", rotation=0)
save_plot("top5_candidate_overlap.png")


# 4: Rule-ML consistency
data = consistency.copy()

data["group"] = (
    data["model"].astype(str) + " - " +
    data["method"].astype(str)
)

fig, ax = plt.subplots(figsize=(12, 6))
pivot = data.pivot(
    index="tier1_level",
    columns="group",
    values="ml_flagged_pct"
)
pivot.plot(kind="bar", ax=ax)

ax.set_title("Tier 1 and ML Screening Consistency")
ax.set_xlabel("Tier 1 screening level")
ax.set_ylabel("ML-flagged vessels (%)")
ax.legend(title="Model and algorithm", bbox_to_anchor=(1.02, 1))
ax.tick_params(axis="x", rotation=15)
save_plot("rule_ml_consistency.png")


# 5: Model D top-10 anomaly scores
fig, ax = plt.subplots(figsize=(10, 6))

for method, group in cases.groupby("method"):
    group = group.sort_values("rank")
    ax.plot(
        group["rank"],
        group["anomaly_score"],
        marker="o",
        label=method
    )

ax.set_title("Model D: Top-10 Anomaly Scores")
ax.set_xlabel("Anomaly rank (1 = highest-ranked candidate)")
ax.set_ylabel("Anomaly score")
ax.legend(title="Algorithm")
ax.set_xticks(range(1, 11))
save_plot("model_d_top10_scores.png")


# 6: Model D candidate screening profiles
profile = (
    cases.groupby(["method", "tier1_screening_level"])
    .size()
    .unstack(fill_value=0)
)

fig, ax = plt.subplots(figsize=(9, 6))
profile.plot(kind="bar", stacked=True, ax=ax)

ax.set_title("Model D Top-10 Candidates: Tier 1 Screening Profiles")
ax.set_xlabel("Anomaly detection algorithm")
ax.set_ylabel("Number of candidates")
ax.legend(title="Tier 1 screening level")
ax.tick_params(axis="x", rotation=0)
save_plot("model_d_candidate_profiles.png")


print("\nAll evaluation plots generated.")
print(f"Plot directory: {PLOTS}")
