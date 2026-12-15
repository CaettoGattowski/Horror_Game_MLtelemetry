from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# PATHS
BASE_DIR = Path("reports/project_B_KPCA_SVM/model_comparison")
RESULTS_FILE = BASE_DIR / "model_comparison_summary.csv"
OUTPUT_FILE = BASE_DIR / "project_B_final_final_comparison.png"

# LOAD DATA
df = pd.read_csv(RESULTS_FILE)

df["dataset"] = (df["dataset"].astype(str).str.lower().str.replace("addaptive", "adaptive", regex=False))

df["comparison_model"] = df["comparison_model"].astype(str)

df["training_size"] = pd.to_numeric(df["training_size"], errors="coerce")

metric_columns = [
    "accuracy_mean",
    "accuracy_std",
    "macro_f1_mean",
    "macro_f1_std"
]

for col in metric_columns:

    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

    df[col] = pd.to_numeric(df[col], errors="coerce")


# CLASSIFICATION DATA
def classification_comparison(dataset):

    subset = df[df["dataset"] == dataset].copy()

    if subset.empty:
        raise ValueError(f"No results found for dataset: {dataset}")

    model_order = [
        "SVM - LINEAR",
        "SVM - POLYNOMIAL",
        "SVM - RBF",
        "SVM - COMBINED",
        "Nearest Neighbor",
        "Nearest Class Centroid",
        "KPCA + LDA",
        "KPCA + SVM"
    ]

    # select the largest available training size for each model
    subset = subset[subset["comparison_model"].isin(model_order)].copy()

    subset = subset.sort_values("training_size")

    subset = subset.groupby("comparison_model", as_index=False, group_keys=False).tail(1)

    subset["comparison_model"] = pd.Categorical(subset["comparison_model"], categories=model_order,ordered=True)

    subset = subset.sort_values("comparison_model")

    return subset


# PLOT
def plot_classification(ax, results, title):

    models = results["comparison_model"].astype(str).tolist()

    x = np.arange(len(models))

    width = 0.35

    accuracy = results["accuracy_mean"].to_numpy() * 100

    macro_f1 = results["macro_f1_mean"].to_numpy() * 100

    accuracy_std = results["accuracy_std"].fillna(0).to_numpy() * 100

    macro_f1_std = results["macro_f1_std"].fillna(0).to_numpy() * 100

    bar1 = ax.bar(
        x - width / 2,
        accuracy,
        width,
        yerr=accuracy_std,
        capsize=4,
        label="Accuracy"
    )

    bar2 = ax.bar(
        x + width / 2,
        macro_f1,
        width,
        yerr=macro_f1_std,
        capsize=4,
        label="Macro F1"
    )

    # add percentage labels above each classification bar
    for bars in (bar1, bar2):

        for bar in bars:

            height = bar.get_height()

            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8
            )

    ax.set_xticks(x)

    ax.set_xticklabels(models, rotation=20, ha="right")

    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)


# FIGURE
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# ADAPTIVE DIFFICULTY
adaptive_cls = classification_comparison("adaptive_difficulty")

plot_classification(axes[0], adaptive_cls, "Adaptive Difficulty - Classification")

# THREAT ENCOUNTER
threat_cls = classification_comparison("threat_encounter")

plot_classification(axes[1], threat_cls, "Threat Encounter - Classification")

fig.suptitle("Project B - Classification Model Comparison", fontsize=16)

plt.tight_layout()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

plt.show()

print(f"Figure saved to: {OUTPUT_FILE}")

print("\nSelected training sizes:")

for dataset, results in [
    ("Adaptive Difficulty", adaptive_cls),
    ("Threat Encounter", threat_cls)
]:

    print(f"\n{dataset}:")

    for _, row in results.iterrows():

        print(
            f"{row['comparison_model']}: "
            f"{int(row['training_size'])} samples"
        )