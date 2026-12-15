import os
import time
import json
import warnings
import numpy as np
import pandas as pd

from preprocessing.adaptive_difficulty_classification_preprocessing import (get_folds as get_adaptive_classification_folds)
from preprocessing.threat_encounter_classification_preprocessing import (get_folds as get_threat_classification_folds)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import KernelPCA
from models.kpca_svm import KPCA_SVM
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")

# CONFIGURATION
RANDOM_STATE = 42

OUTER_FOLDS = 5

INNER_FOLDS = 3

# TRAINING SUBSET SIZES
# KPCA constructs a kernel matrix whose memory cost grows quadratically with the number of training samples
TRAINING_SIZES = [250, 500, 1000, 2000, 10000]

# DATASETS / FOLDS
DATASETS = {
    "adaptive_difficulty": get_adaptive_classification_folds,
    "threat_encounter": get_threat_classification_folds
}

OUTPUT_DIR = "reports/project_B_KPCA_SVM"


# PARAMETER GRID
PARAMETER_GRID = [
    {
        "kernel": ["linear"],
        "n_components": [5, 10, 15],
        "svm_kernel": ["linear", "rbf"],
        "svm_C": [0.1, 1, 10],
        "svm_gamma": ["scale", 0.01, 0.1]
    },
    {
        "kernel": ["rbf"],
        "n_components": [5, 10, 15],
        "gamma": [0.001, 0.01, 0.1],
        "svm_kernel": ["linear", "rbf"],
        "svm_C": [0.1, 1, 10],
        "svm_gamma": ["scale", 0.01, 0.1]
    },
    {
        "kernel": ["poly"],
        "n_components": [5, 10, 15],
        "gamma": [0.01],
        "degree": [2, 3],
        "coef0": [1.0],
        "svm_kernel": ["linear", "rbf"],
        "svm_C": [0.1, 1, 10],
        "svm_gamma": ["scale", 0.01, 0.1]
    }
]


# MODEL PIPELINE
def create_kpca_svm_pipeline():
    return KPCA_SVM(
        eigen_solver="arpack",
        random_state=RANDOM_STATE
    )

# SELECT TRAINING SUBSET
def select_training_subset(fold_data, training_size, fold):
    X_train_raw = fold_data["X_train_raw"]

    y_train = fold_data["y_train"]

    actual_training_size = min(training_size, len(X_train_raw))

    rng = np.random.default_rng(RANDOM_STATE + fold)

    shuffled_indices = rng.permutation(len(X_train_raw))

    selected_indices = shuffled_indices[:actual_training_size]

    return (
        X_train_raw.iloc[selected_indices].reset_index(drop=True),
        y_train.iloc[selected_indices].reset_index(drop=True),
        actual_training_size
    )

# SAVE CONFUSION MATRIX
def save_confusion_matrix(y_true, y_pred, dataset_name, fold, training_size):
    labels = sorted(
        pd.unique(
            pd.concat([
                pd.Series(y_true),
                pd.Series(y_pred)
            ])
        ),
        key=str
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=[f"Actual_{label}" for label in labels], columns=[f"Predicted_{label}" for label in labels])

    filename = (f"{dataset_name}_fold_{fold}_size_{training_size}_confusion_matrix.csv")

    output_path = os.path.join(OUTPUT_DIR, filename)

    cm_df.to_csv(output_path)

    return cm

# SAVE PREDICTIONS
def save_prediction(X_validation, y_true, y_pred, dataset_name, fold, training_size):
    predictions_df = X_validation.copy()

    predictions_df["actual"] = np.asarray(y_true)

    predictions_df["predicted"] = np.asarray(y_pred)

    predictions_df["correct"] = (predictions_df["actual"] == predictions_df["predicted"])

    predictions_df["fold"] = fold

    predictions_df["training_size"] = training_size

    filename = (f"{dataset_name}_fold_{fold}_size_{training_size}_prediction.csv")

    predictions_df.to_csv(os.path.join(OUTPUT_DIR, filename), index=False)

    return (int(predictions_df["correct"].sum()), int((~predictions_df["correct"]).sum()))

# EVALUATE ONE DATASET
def evaluate_dataset(dataset_name, get_folds):
    folds = get_folds()

    fold_results = []

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset_name}")
    print("=" * 65)

    for fold_data in folds:

        fold = fold_data["fold"]

        X_validation = fold_data["X_validate_raw"].reset_index(drop=True)

        y_validation = fold_data["y_validate"].reset_index(drop=True)

        for training_size in TRAINING_SIZES:

            X_train, y_train, actual_training_size = select_training_subset(fold_data, training_size, fold)

            print("\n" + "-" * 65)
            print(f"{dataset_name} | OUTER FOLD {fold} | Training size {actual_training_size}")
            print("-" * 65)

            if y_train.nunique() < 2:
                raise ValueError(
                    f"Fold {fold} contains fewer than two "
                    "classes in its training subset."
                )
            # inner cross-validation for parameter selection
            inner_cv = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

            pipeline = create_kpca_svm_pipeline()

            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=PARAMETER_GRID,
                scoring="f1_macro",
                cv=inner_cv,
                refit=True,
                n_jobs=1,
                verbose=0,
                error_score="raise"
            )

            print("\nRunning inner parameter search...")

            start_time = time.perf_counter()

            grid_search.fit(X_train, y_train)

            training_time = (time.perf_counter() - start_time)

            best_model = grid_search.best_estimator_

            best_parameters = grid_search.best_params_

            print("\nBest parameters:")
            print(best_parameters)
            print(
                f"Best inner CV Macro F1: "
                f"{grid_search.best_score_:.4f}"
            )

            # training predictions
            y_train_pred = best_model.predict(X_train)

            train_accuracy = accuracy_score(y_train, y_train_pred)

            train_macro_f1 = f1_score(y_train, y_train_pred, average="macro", zero_division=0)

            # validation predictions
            y_validation_pred = best_model.predict(X_validation)

            validation_accuracy = accuracy_score(y_validation, y_validation_pred)

            validation_macro_f1 = f1_score(y_validation, y_validation_pred, average="macro", zero_division=0)

            # confusion matrices
            train_cm = save_confusion_matrix(y_train, y_train_pred, dataset_name, fold, actual_training_size)

            validation_cm = save_confusion_matrix(y_validation, y_validation_pred, dataset_name, fold, actual_training_size)

            # correct and incorrect examples
            correct_count, incorrect_count = save_prediction(X_validation, y_validation, y_validation_pred, dataset_name, fold, actual_training_size)

            # classification report
            report = classification_report(y_validation, y_validation_pred, output_dict=True, zero_division=0)
            
            report_df = pd.DataFrame(report).transpose()

            report_filename = (f"{dataset_name}_fold_{fold}_size_{actual_training_size}_classification_report.csv")

            report_df.to_csv(os.path.join(OUTPUT_DIR, report_filename))

            # store fold results
            result = {
                "dataset": dataset_name,
                "task": "classification",
                "model": "KPCA + SVM",
                "kpca_kernel": best_parameters.get("kernel"),
                "svm_kernel": best_parameters.get("svm_kernel"),
                "fold": fold,
                "training_size": actual_training_size,
                "kpca_n_components": best_parameters.get("n_components"),
                "kpca_gamma": best_parameters.get("gamma", np.nan),
                "kpca_degree": best_parameters.get("degree", np.nan),
                "kpca_coef0": best_parameters.get("coef0", np.nan),
                "svm_C": best_parameters.get("svm_C"),
                "svm_gamma": best_parameters.get("svm_gamma"),
                "inner_cv_macro_f1": grid_search.best_score_,
                "train_accuracy": train_accuracy,
                "train_macro_f1": train_macro_f1,
                "accuracy": validation_accuracy,
                "macro_f1": validation_macro_f1,
                "training_time_seconds": training_time,
                "correct_predictions": correct_count,
                "incorrect_predictions": incorrect_count,
                "confusion_matrix": json.dumps(validation_cm.tolist()),
                "best_parameters": json.dumps(best_parameters, default=str)
            }
            fold_results.append(result)
            print("\nFold results:")
            print(f"Training Accuracy:    {train_accuracy:.4f}")
            print(f"Training Macro F1:    {train_macro_f1:.4f}")
            print(f"Validation Accuracy:  {validation_accuracy:.4f}")
            print(f"Validation Macro F1:  {validation_macro_f1:.4f}")
            print(f"Training time:        {training_time:.2f} seconds")
            print(f"Correct predictions:  {correct_count}")
            print(f"Incorrect predictions:{incorrect_count}")
            print("\nValidation classification report:")
            print(classification_report(y_validation, y_validation_pred, zero_division=0))

    # SAVE DATASET RESULTS
    results_df = pd.DataFrame(fold_results)

    results_filename = (f"{dataset_name}_fold_results.csv")

    results_df.to_csv(os.path.join(OUTPUT_DIR, results_filename), index=False)

    return results_df

# MAIN
def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = []

    total_start_time = time.perf_counter()

    for dataset_name, get_folds in DATASETS.items():
        results_df = evaluate_dataset(dataset_name, get_folds)

        all_results.append(results_df)

    # combined results
    combined_results = pd.concat(all_results, ignore_index=True)
    combined_results.to_csv(os.path.join(OUTPUT_DIR, "kpca_svm_all_fold_results.csv"), index=False)

    summary = (combined_results.groupby(["dataset", "task", "model", "kpca_kernel", "training_size"])[["accuracy", "macro_f1", "training_time_seconds"]].agg(["mean", "std"]).reset_index())

    summary.to_csv(os.path.join(OUTPUT_DIR, "kpca_svm_summary.csv"), index=False)

    total_time = (time.perf_counter() - total_start_time)

    print("\n" + "=" * 65)
    print("KPCA + SVM EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Total execution time: {total_time:.2f} seconds")
    print(f"Results saved in: {OUTPUT_DIR}")
    
if __name__ == "__main__":
    main()