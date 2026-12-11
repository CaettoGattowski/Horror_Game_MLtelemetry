
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SVM_RESULTS = PROJECT_ROOT / "reports/project_A_SVM/tuned_svm_evaluation_results.csv"

NEAREST_RESULTS = PROJECT_ROOT / "reports/project_A_SVM/nearest_neighbor_evaluation_results.csv"

KPCA_RESULTS = PROJECT_ROOT / "reports/project_B_KPCA_LDA/kpca_lda_all_fold_results.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports/project_B_KPCA_LDA/model_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REQUIRED_COLUMNS = ["dataset", "task", "model", "fold", "training_size", "training_time_seconds", "accuracy", "macro_f1"]

def load_results(path):
    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    return df[df["task"] == "classification"].copy()

svm = load_results(SVM_RESULTS)

nearest = load_results(NEAREST_RESULTS)

kpca = load_results(KPCA_RESULTS)

kpca_dedup_columns = ["dataset", "task", "model", "kernel", "fold", "training_size", "n_components", "gamma", "degree", "coef0"]

kpca_dedup_columns = [column for column in kpca_dedup_columns if column in kpca.columns]

kpca = kpca.drop_duplicates(subset=kpca_dedup_columns, keep="first")

common_sizes = sorted(set(svm["training_size"]) & set(kpca["training_size"]))

if not common_sizes:
    raise ValueError("No common training sizes between SVM and KPCA + LDA.")

svm = svm[svm["training_size"].isin(common_sizes)].copy()

kpca = kpca[kpca["training_size"].isin(common_sizes)].copy()

nearest = nearest[nearest["training_size"].isin(common_sizes)].copy()

svm["comparison_model"] = "SVM - " + svm["kernel"].astype(str).str.upper()

kpca["comparison_model"] = "KPCA + LDA"

nearest["comparison_model"] = nearest["model"].astype(str)

comparison_data = pd.concat([svm, nearest, kpca], ignore_index=True)

metrics = ["accuracy", "macro_f1", "training_time_seconds"]

summary = comparison_data.groupby(["dataset", "comparison_model", "training_size"])[metrics].agg(["mean", "std"]).reset_index()

summary.columns = ["_".join(str(part) for part in column if part).rstrip("_") if isinstance(column, tuple) else column for column in summary.columns]

summary.to_csv(OUTPUT_DIR / "model_comparison_summary.csv", index=False)


for dataset in sorted(set(svm["dataset"]) & set(kpca["dataset"])):

    svm_dataset = svm[svm["dataset"] == dataset].copy()

    kpca_dataset = kpca[kpca["dataset"] == dataset].copy()

    nearest_dataset = nearest[nearest["dataset"] == dataset].copy()

    common_sizes = sorted(set(svm_dataset["training_size"]) & set(kpca_dataset["training_size"]))

    svm_dataset = svm_dataset[svm_dataset["training_size"].isin(common_sizes)]

    kpca_dataset = kpca_dataset[kpca_dataset["training_size"].isin(common_sizes)]

    nearest_dataset = nearest_dataset[nearest_dataset["training_size"].isin(common_sizes)]

    svm_dataset["comparison_model"] = "SVM - " + svm_dataset["kernel"].astype(str).str.upper()

    kpca_dataset["comparison_model"] = "KPCA + LDA"

    nearest_dataset["comparison_model"] = nearest_dataset["model"].astype(str)

    dataset_data = pd.concat([svm_dataset, nearest_dataset, kpca_dataset], ignore_index=True)

    for metric, title in [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("training_time_seconds", "Training Time")]:

        plt.figure(figsize=(10, 6))

        for model in dataset_data["comparison_model"].unique():

            model_data = dataset_data[dataset_data["comparison_model"] == model]

            grouped = model_data.groupby("training_size")[metric].agg(["mean", "std"]).reset_index()

            plt.errorbar(grouped["training_size"], grouped["mean"], yerr=grouped["std"].fillna(0), marker="o", capsize=4, label=model)

        plt.title(f"{dataset.replace('_', ' ').title()} - Classification - {title}")

        plt.xlabel("Training samples")
        plt.ylabel(title)

        plt.xticks(common_sizes)

        plt.legend()

        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig(OUTPUT_DIR / f"{dataset}_{metric}_comparison.png", dpi=300)
        plt.close()

print(f"Common training sizes: {common_sizes}")
print(f"Comparison results saved to: {OUTPUT_DIR}")
