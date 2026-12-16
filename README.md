# Horror Game Telemetry & Machine Learning

## Overview

This project serves as the first assignment for the course **Computational Intelligence and Statistical Learning**, part of the first semester of the master's degree in **Digital Media and Computational Intelligence**.

The project explores the application of Machine Learning techniques to horror game telemetry, focusing on player difficulty adaptation and threat encounter prediction and categorization.

The main goal is to investigate how gameplay-related features can be used to model difficulty levels and threat-related events, and to compare the performance of different machine learning algorithms across classification and regression tasks.

The project combines synthetic gameplay telemetry datasets, preprocessing pipelines, cross-validation, baseline model evaluation, hyperparameter tuning, dimensionality reduction, and comparative analysis.

## Project Scope

The project focuses on two core aspects of horror game gameplay:

- **Adaptive Difficulty:** Modeling gameplay difficulty based on telemetry features, with the goal of predicting difficulty categories and recommended difficulty values.
- **Threat Encounters:** Modeling threat-related gameplay events, focusing on encounter categorization and predicting the time until the next threat event.

The experiments are conducted using synthetic telemetry data. They are intended to investigate model behavior, performance, and suitability for potential game systems rather than to represent real player behavior.

## Datasets

Two datasets are used throughout the project:

| Dataset | Samples | Features | Classification Target | Regression Target |
|---|---:|---:|---|---|
| Adaptive Difficulty | 30,000 | 16 | `difficulty_category` | `recommended_difficulty` |
| Threat Encounter | 3,000 | 15 | `encounter_category` | `time_to_next_threat_event` |

The datasets contain gameplay-related features designed to represent different aspects of the game state and player experience.

## Prediction Tasks

Each dataset is investigated through two Machine Learning tasks.

### 1. Classification

Classification models are used to predict discrete gameplay categories.

- **Adaptive Difficulty:** Predict the appropriate difficulty category.
- **Threat Encounter:** Predict the threat encounter category.

### 2. Regression

Regression models are used to predict continuous gameplay-related values.

- **Adaptive Difficulty:** Estimate the recommended difficulty value.
- **Threat Encounter:** Estimate the time until the next threat event.

## Machine Learning Models

The project evaluates and compares different model families to investigate their predictive performance and behavior.

### Support Vector Machines

SVM-based models are evaluated using different kernel configurations:

- Linear
- Polynomial
- Radial Basis Function (RBF)
- Combined kernel

Both classification and regression variants are investigated:

- **SVM** for classification.
- **SVR** for regression.

Experiments include baseline configurations as well as hyperparameter-tuned models.

### Nearest Neighbor Methods

Additional classification models are included as comparison baselines:

- **1-Nearest Neighbor (1-NN):** Classifies samples based on their nearest training instance.
- **Nearest Class Centroid (NCC):** Assigns samples to the class whose centroid is closest in feature space.

These models provide alternative approaches to classification and help evaluate how different learning strategies perform on the telemetry datasets.

### Kernel Principal Component Analysis and Linear Discriminant Analysis

Project B introduces a dimensionality-reduction and classification approach based on two sequential techniques:

- **Kernel Principal Component Analysis (KPCA):** Applies a kernel-based transformation to map the original feature space into a new representation, allowing nonlinear structures in the data to be captured.
- **Linear Discriminant Analysis (LDA):** Uses the transformed feature representation to perform supervised classification.

The two methods are combined in a pipeline:

`StandardScaler → KernelPCA → LinearDiscriminantAnalysis`

Different KPCA kernel configurations are investigated:

- Linear
- RBF
- Polynomial

Hyperparameter selection is performed through inner cross-validation using Macro F1-score.

KPCA constructs a kernel matrix whose memory requirements grow quadratically with the number of training samples. For this reason, Project B uses fixed maximum training subsets:

| Dataset | Maximum Training Subset |
|---|---:|
| Adaptive Difficulty | 24,000 |
| Threat Encounter | 2,400 |

These limits apply to the training data used by the KPCA evaluation, not to the total dataset size.

## Experimental Methodology

The evaluation methodology is designed to provide a consistent comparison between models.

- **5-fold cross-validation**
- Shuffled data splits with a fixed random seed (`42`)
- Feature standardization using `StandardScaler`
- Scaling fitted exclusively on training folds to avoid data leakage
- Consistent evaluation splits across model comparisons
- Baseline and tuned model evaluation
- Hyperparameter selection through inner cross-validation

Hyperparameter tuning is performed using a 3-fold inner cross-validation process. Classification models are tuned using Macro F1, while regression models are tuned using R².

For Project B, the KPCA and LDA transformations are included in a scikit-learn pipeline. This ensures that feature scaling and dimensionality reduction are fitted within the training process rather than using information from the validation data.

## Evaluation Metrics

### Classification

- **Accuracy:** Overall proportion of correctly classified samples.
- **Macro F1-score:** Average F1-score across classes, treating each class equally regardless of its frequency.

### Regression

- **R² (Coefficient of Determination):** Measures the proportion of variance explained by the model.
- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more strongly.

Confusion matrices are also generated for classification experiments to provide additional insight into class-level prediction behavior.

## Project A — Model Evaluation & Comparison

Project A focuses on evaluating and comparing SVM/SVR kernel configurations and nearest-neighbor classification methods.

The experiments investigate:

- Baseline vs. tuned model performance
- The effect of different kernel configurations
- Performance across different training dataset sizes
- Classification vs. regression performance
- Comparisons between SVM-based and nearest-neighbor approaches
- The relative importance of Accuracy and Macro F1 in classification
- Regression performance using R², MAE, and RMSE

Comparative visualizations are generated to summarize the results across datasets and tasks.

The following figure showcases the comparison of the results across the full datasets of 30,000 samples for Adaptive Difficulty and 3,000 samples for Threat Encounter.

![Project A Model Comparison](image.png)

## Project B — Kernel PCA + LDA and Model Comparison

Project B extends the experiments of Project A by introducing **Kernel Principal Component Analysis (KPCA) combined with Linear Discriminant Analysis (LDA)**.

The main objective is to investigate whether a kernel-based feature-space transformation can provide a useful representation of the gameplay telemetry data for classification.

The KPCA + LDA pipeline is evaluated on both datasets:

- **Adaptive Difficulty:** Classification of `difficulty_category`.
- **Threat Encounter:** Classification of `encounter_category`.

The evaluation follows the same general experimental framework of Project A, using 5-fold outer cross-validation, a fixed random seed, and 3-fold inner cross-validation for hyperparameter selection.

Due to the computational and memory requirements of Kernel PCA, the evaluation uses maximum training subsets of 24,000 samples for Adaptive Difficulty and 2,400 samples for Threat Encounter.

### Model Comparison

The results of Project B are compared with the classification results already obtained in Project A.

The comparison includes:

- KPCA + LDA
- SVM with Linear kernel
- SVM with Polynomial kernel
- SVM with RBF kernel
- SVM with Combined kernel
- 1-Nearest Neighbor
- Nearest Class Centroid

The comparison uses the following metrics:

- **Accuracy**
- **Macro F1-score**
- **Training Time**

For each dataset, the comparison visualization uses the results corresponding to the largest available training size for each model. Accuracy and Macro F1 are presented together, while standard deviation is used to illustrate the variation across the cross-validation folds.

The purpose of this comparison is to examine the relative performance of the KPCA + LDA approach against the classification methods investigated in Project A.

The following figure presents the classification model comparison for both datasets.

![Project B Classification Model Comparison](reports/project_B_KPCA_LDA/model_comparison/project_B_final_comparison.png)

### KPCA + SVM Classification

An additional classification approach was implemented by combining Kernel Principal Component Analysis (KPCA) with a Support Vector Machine (SVM) classifier.

The method consists of three main stages:

1. **Standardization:** StandardScaler is used to standardize the input features.
2. **Nonlinear Dimensionality Reduction:** Kernel PCA transforms the original feature space into a lower-dimensional representation using different kernel functions.
3. **Classification:** An SVM classifier is trained using the transformed features to predict the target classes.

The complete pipeline is:

`StandardScaler → KernelPCA → SVC`

The KPCA and SVM hyperparameters are optimized using GridSearchCV with 3-fold inner cross-validation and Macro F1 as the optimization metric. The final evaluation follows the same 5-fold cross-validation strategy used by the other classification approaches.

The KPCA + SVM approach is evaluated alongside:
- SVM with Linear, Polynomial, RBF and Combined kernels.
- 1-Nearest Neighbor.
- Nearest Class Centroid.
- KPCA + LDA.

![alt text](image-1.png)


#### Results and Observations

KPCA + SVM achieves competitive classification performance on the Adaptive Difficulty dataset. At 10,000 training samples, it reaches 72.53% Accuracy and 73.61% Macro F1.

On the Threat Encounter dataset, at 2,400 training samples, it achieves 56.07% Accuracy and 45.11% Macro F1. These results are lower than those obtained by the original SVM approaches and KPCA + LDA.

Although KPCA + SVM provides a nonlinear feature representation before classification, its computational cost is considerably higher than that of the other evaluated methods. This becomes particularly noticeable as the training dataset grows.

Overall, KPCA + SVM demonstrates that combining nonlinear dimensionality reduction with SVM classification is a viable approach, but it does not consistently improve classification performance enough to justify its additional computational cost.

### Project B Limitations

The KPCA + LDA experiment focuses on classification. It does not replace the regression experiments conducted in Project A.

Furthermore, the maximum training subsets used for KPCA are determined by its computational and memory requirements. Consequently, the KPCA results should be interpreted with consideration of the training subset used during its evaluation.

## Goals

The broader goals of this project are to:

1. Investigate how Machine Learning can support horror game difficulty modeling.
2. Explore threat encounter categorization and threat timing prediction.
3. Compare different Machine Learning algorithms under a consistent evaluation methodology.
4. Study the impact of hyperparameter tuning on model performance.
5. Investigate the use of dimensionality reduction and transformed feature spaces for gameplay classification.
6. Identify strengths, weaknesses, and trade-offs between model families.
7. Establish an experimental foundation for future gameplay telemetry modeling.

## Limitations

- The datasets are synthetic and do not represent actual player telemetry.
- Model performance reflects the characteristics of the generated datasets.
- Results should not be interpreted as evidence of real-world player behavior or production-ready game balancing.
- Kernel PCA introduces additional computational and memory requirements, which influence the maximum training subset used in Project B.
- Further validation using real gameplay telemetry would be required before applying these models to a live game.

## Future Work

Potential future directions include:

- Exploring additional Machine Learning algorithms.
- Investigating alternative dimensionality-reduction techniques and feature-space transformations.
- Expanding the experimental framework to additional gameplay prediction tasks.
- Evaluating models using real or more realistic gameplay telemetry.
- Investigating how predictions could be integrated into adaptive horror game systems.

## Disclaimer 1.0

This repository is an experimental Machine Learning project focused on horror game telemetry modeling, predictive gameplay systems, and algorithmic evaluation. It is not a complete game implementation or a production-ready adaptive difficulty system.

## Disclaimer 2.0 — Use of AI Tools

It is important to disclose the use of AI-assisted tools, such as Large Language Models (LLMs) for coding assistance and DeepL for translations.

Initially, LLMs were mainly used as a guidance tool to help identify appropriate documentation and reference materials, which I could then study in order to develop the various scripts required for the assignment.

As the project progressed, LLM assistance was also used to review scripts, identify potential issues, suggest corrections, and provide direct solutions when necessary. This support acted as a form of continuous reinforcement throughout the development process, without implying that AI completed the entire project or that it played no role at all.

LLMs were particularly helpful with time-consuming tasks and areas I found more challenging, such as generating plotting and visualization code, comparing experimental results, and improving my understanding of the data. In these cases, generated code was evaluated and tested to determine whether it fulfilled the intended requirements.

The use of AI tools was considered necessary due to the time constraints and demanding nature of the assignment. Although these tools provided significant assistance and guidance, I believe that, given more time, I could have completed the project independently while maintaining an appropriate standard of work.

