
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


OUTPUT_DIR = Path("ai/outputs")
PLOT_DIR = OUTPUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["A", "B", "C", "D"]


def plot_distributions(filename, title, output_name, score_label):
    path = OUTPUT_DIR / filename
    df = pd.read_parquet(path)

    required = {"model", "anomaly_score"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns in {filename}: {missing}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, model in zip(axes, MODELS):
        scores = df.loc[
            df["model"] == model, "anomaly_score"
        ].dropna()

        if scores.empty:
            raise ValueError(f"No scores found for Model {model}")

        ax.hist(scores, bins=50, edgecolor="black", alpha=0.75)

        percentile_95 = scores.quantile(0.95)
        ax.axvline(
            percentile_95,
            linestyle="--",
            linewidth=2,
            label="95th percentile"
        )

        ax.set_title(f"Model {model} (n={len(scores)})")
        ax.set_xlabel(score_label)
        ax.set_ylabel("Number of vessels")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    output_path = PLOT_DIR / output_name
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


# Isolation Forest distributions
plot_distributions(
    "tier2_isolation_forest_results.parquet",
    "Isolation Forest Anomaly Score Distributions",
    "iforest_score_distribution.png",
    "Anomaly score (higher = more unusual)"
)

# Autoencoder distributions
plot_distributions(
    "tier3_autoencoder_results.parquet",
    "Autoencoder Reconstruction Error Distributions",
    "autoencoder_score_distribution.png",
    "Reconstruction error (higher = poorer reconstruction)"
)

print("\nBoth score-distribution plots generated.")
