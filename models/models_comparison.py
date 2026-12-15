from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SVM_RESULTS = PROJECT_ROOT / "reports/project_A_SVM/tuned_svm_evaluation_results.csv"

NEAREST_RESULTS = PROJECT_ROOT / "reports/project_A_SVM/nearest_neighbor_evaluation_results.csv"

KPCA_LDA_RESULTS = PROJECT_ROOT / "reports/project_B_KPCA_LDA/kpca_lda_all_fold_results.csv"

KPCA_SVM_RESULTS = PROJECT_ROOT / "reports/project_B_KPCA_SVM/kpca_svm_all_fold_results.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports/project_B_KPCA_SVM/model_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TRAINING_SIZE = 24000

REQUIRED_COLUMNS = [
    "dataset",
    "task",
    "model",
    "fold",
    "training_size",
    "training_time_seconds",
    "accuracy",
    "macro_f1"
]


def load_results(path):
    df = pd.read_csv(path)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    return df[df["task"] == "classification"].copy()


svm = load_results(SVM_RESULTS)

nearest = load_results(NEAREST_RESULTS)

kpca_lda = load_results(KPCA_LDA_RESULTS)

kpca_svm = load_results(KPCA_SVM_RESULTS)


kpca_lda_dedup_columns = ["dataset", "task", "model", "fold", "training_size", "kernel", "n_components", "gamma", "degree", "coef0"]

kpca_lda_dedup_columns = [column for column in kpca_lda_dedup_columns if column in kpca_lda.columns]

kpca_lda = kpca_lda.drop_duplicates(subset=kpca_lda_dedup_columns, keep="first")


kpca_svm_dedup_columns = [
    "dataset", "task", "model", "fold", "training_size",
    "kpca_kernel", "svm_kernel", "kpca_n_components",
    "kpca_gamma", "kpca_degree", "kpca_coef0",
    "svm_C", "svm_gamma"
]

kpca_svm_dedup_columns = [column for column in kpca_svm_dedup_columns if column in kpca_svm.columns]

kpca_svm = kpca_svm.drop_duplicates(subset=kpca_svm_dedup_columns, keep="first")


svm = svm[svm["training_size"] <= MAX_TRAINING_SIZE].copy()

nearest = nearest[nearest["training_size"] <= MAX_TRAINING_SIZE].copy()

kpca_lda = kpca_lda[kpca_lda["training_size"] <= MAX_TRAINING_SIZE].copy()

kpca_svm = kpca_svm[kpca_svm["training_size"] <= MAX_TRAINING_SIZE].copy()


svm["comparison_model"] = "SVM - " + svm["kernel"].astype(str).str.upper()

kpca_lda["comparison_model"] = "KPCA + LDA"

kpca_svm["comparison_model"] = "KPCA + SVM"

nearest["comparison_model"] = nearest["model"].astype(str)


comparison_data = pd.concat([svm, nearest, kpca_lda, kpca_svm], ignore_index=True)


metrics = ["accuracy", "macro_f1", "training_time_seconds"]

summary = comparison_data.groupby(["dataset", "comparison_model", "training_size"])[metrics].agg(["mean", "std"]).reset_index()

summary.columns = ["_".join(str(part) for part in column if part).rstrip("_") if isinstance(column, tuple) else column for column in summary.columns]

summary.to_csv(OUTPUT_DIR / "model_comparison_summary.csv", index=False)


for dataset in sorted(comparison_data["dataset"].unique()):

    dataset_data = comparison_data[comparison_data["dataset"] == dataset].copy()

    dataset_training_sizes = sorted(dataset_data["training_size"].unique())

    for metric, title in [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("training_time_seconds", "Training Time")
    ]:

        plt.figure(figsize=(10, 6))

        for model in dataset_data["comparison_model"].unique():

            model_data = dataset_data[dataset_data["comparison_model"] == model]

            grouped = model_data.groupby("training_size")[metric].agg(["mean", "std"]).reset_index()

            plt.errorbar(
                grouped["training_size"],
                grouped["mean"],
                yerr=grouped["std"].fillna(0),
                marker="o",
                capsize=4,
                label=model
            )

        plt.title(f"{dataset.replace('_', ' ').title()} - Classification - {title}")

        plt.xlabel("Training samples")
        plt.ylabel(title)

        plt.xticks(dataset_training_sizes)

        plt.legend()

        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig(OUTPUT_DIR / f"{dataset}_{metric}_comparison.png", dpi=300)

        plt.close()


print(f"Maximum training size: {MAX_TRAINING_SIZE}")

print("Available training sizes per model:")

for model in sorted(comparison_data["comparison_model"].unique()):
    sizes = sorted(
        comparison_data.loc[
            comparison_data["comparison_model"] == model,
            "training_size"
        ].unique()
    )
    print(f"{model}: {sizes}")

print(f"Comparison results saved to: {OUTPUT_DIR}")