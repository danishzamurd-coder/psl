# Supervised Model Development Summary

## 1. Project

Batter Dismissal-Risk Analysis System for PSL

## 2. Dataset

- Total delivery records: 83,799
- Total matches: 357
- Positive dismissal records: 4,339
- Negative records: 79,460

## 3. Data Splitting

Chronological, match-aware split.

**Training:**

- Matches: 285
- Records: 67,290
- Date range: 2016-02-04 to 2025-04-14

**Testing:**

- Matches: 72
- Records: 16,509
- Date range: 2025-04-15 to 2026-05-03

No match overlap between training and testing.

## 4. Feature Engineering

- 10 base features
- 8 historical features
- 18 total input features

Historical features use information from earlier deliveries or strictly earlier match dates.

Current delivery outcome fields were excluded to prevent target leakage.

## 5. Logistic Regression Model

Algorithm: Logistic Regression  
Class weighting: Balanced  
Categorical encoding: One-Hot Encoding  
Unknown categories: Ignored  
Solver: liblinear  
Maximum iterations: 1000

## 6. Logistic Regression Validation and Threshold Selection

- Validation split was chronological.
- Threshold selection used validation data only.
- Selected threshold: 0.55
- Selection criterion: Highest F1-score among tested thresholds.
- Best validation F1-score: 0.1176

## 7. Logistic Regression Final Test Evaluation

Threshold: 0.55

- Precision: 0.067414
- Recall: 0.390969
- F1-score: 0.114998
- PR-AUC: 0.065195

**Confusion Matrix:**

- True Negatives: 10,690
- False Positives: 4,911
- False Negatives: 553
- True Positives: 355

## 8. Baseline Comparison

- Baseline PR-AUC: 0.0666
- Expanded model PR-AUC: 0.0652

The expanded model did not improve PR-AUC over the baseline model.

## 9. Random Forest Model Development

A Random Forest classifier was developed and evaluated using the same chronological training and testing split.

**Selected validation configuration:**

- Number of estimators: 200
- Maximum depth: 20
- Minimum samples split: 10
- Minimum samples leaf: 5
- Class weighting: Balanced
- Random state: 42
- Provisional threshold: 0.55

The selected validation model was used for validation-based model selection.

The final Random Forest model was subsequently retrained using all 67,290 chronological training records.

## 10. Random Forest Final Test Evaluation

The saved full-training Random Forest model was evaluated on the 16,509-record chronological test set.

**Threshold: 0.55 (Provisional)**

- Precision: 0.090743
- Recall: 0.273128
- F1-score: 0.136226
- PR-AUC: 0.078748

**Confusion Matrix:**

- True Negatives: 13,116
- False Positives: 2,485
- False Negatives: 660
- True Positives: 248

The threshold remains provisional because the threshold was selected using the validation model before the final full-training refit. It has not been independently recalibrated for the refitted model.

## 11. Final Model Comparison

Both models were evaluated on the same chronological test set of 16,509 records using a threshold of 0.55.

| Metric    | Logistic Regression | Random Forest |
| --------- | ------------------: | ------------: |
| Precision |            0.067414 |      0.090743 |
| Recall    |            0.390969 |      0.273128 |
| F1-score  |            0.114998 |      0.136226 |
| PR-AUC    |            0.065195 |      0.078748 |

**Comparison findings:**

- Random Forest achieved higher precision.
- Random Forest achieved a higher F1-score.
- Random Forest achieved a higher PR-AUC.
- Logistic Regression achieved higher recall.

Random Forest performed better in F1-score and PR-AUC at the evaluated threshold, while Logistic Regression identified a larger proportion of actual dismissal events.

Random Forest is therefore stronger on these two overall evaluation measures, but it does not outperform Logistic Regression on every metric.

## 12. Limitations

- Dismissal events are a minority class.
- Precision is low, resulting in false positives.
- Both models miss some actual dismissal events.
- PR-AUC is modest relative to the class distribution.
- Delivery-record counts are not official balls-faced counts.
- Historical strike rates are delivery-record-based.
- Model performance does not establish causal relationships.
- The Random Forest threshold is provisional for the full-training model.
- Further model experiments may be investigated using validation data, without reusing the final test set for tuning.

## 13. Saved Artifacts

**Logistic Regression:**

- `models/final_logistic_regression.joblib`
- `reports/results/final_expanded_model_evaluation.csv`
- `reports/results/baseline_vs_expanded_comparison.csv`
- `reports/results/validation_threshold_analysis.csv`

**Random Forest:**

- `models/selected_random_forest_validation.joblib`
- `models/final_random_forest.joblib`
- `reports/results/final_random_forest_test_evaluation.csv`
- `reports/results/model_comparison_test_results.csv`

**Figures:**

- `reports/figures/final_confusion_matrix.png`
- `reports/figures/final_precision_recall_curve.png`
- `reports/figures/validation_threshold_performance.png`

## 14. Model Verification

The validation model preserves the configuration used for threshold selection and reported validation metrics.

The full-training model was retrained on all 67,290 chronological training records.

Both saved models were reloaded successfully.

The full-training model also passed prediction consistency verification on 100 validation records.

The Random Forest test evaluation was completed using the saved full-training model and the original chronological test split.
