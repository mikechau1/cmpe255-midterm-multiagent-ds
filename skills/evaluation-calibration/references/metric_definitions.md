# Multi-Metric Evaluation Definitions

1. **ROC-AUC (`roc_auc`)**: Area under the Receiver Operating Characteristic curve; threshold-independent ranking metric (pre-registered primary metric).
2. **PR-AUC (`pr_auc`)**: Average Precision under Precision-Recall curve; critical for imbalanced (~24% positive) targets.
3. **F1 (`f1`)**: Harmonic mean of precision and recall at the OOF-derived decision threshold.
4. **Balanced Accuracy (`balanced_accuracy`)**: Mean of TPR (recall) and TNR (specificity).
5. **Accuracy (`accuracy`)**: Overall fraction correct (reported for transparency, never used alone on imbalanced data).
6. **MCC (`mcc`)**: Matthews Correlation Coefficient, robust across class imbalance.
7. **Log-Loss (`log_loss`)**: Proper scoring rule penalizing overconfident errors.
8. **Brier Score (`brier_score`)**: Mean squared error of predicted probabilities; used to compare probability calibration methods.
9. **ECE (`ece`)**: Expected Calibration Error across 15 uniform probability bins.
