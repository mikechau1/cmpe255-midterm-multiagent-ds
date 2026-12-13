# Hyperparameter Search Spaces (Optuna TPE)

| Model | Hyperparameters | Bounds |
|---|---|---|
| `logistic_regression` | `C` | log-uniform `[1e-3, 1e2]` |
| `random_forest` | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | `[200, 600]`, `[4, 24]`, `[1, 20]`, `["sqrt", "log2", 0.5]` |
| `hist_gradient_boosting` | `learning_rate`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` | log `[0.02, 0.3]`, `[15, 127]`, `[10, 100]`, `[0.0, 10.0]` |
| `lightgbm` | `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda` | log `[0.02, 0.25]`, `[15, 127]`, `[10, 100]`, `[0.6, 1.0]`, `[0.6, 1.0]`, `[0.0, 10.0]` |
| `xgboost` | `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda` | log `[0.02, 0.25]`, `[3, 10]`, `[1.0, 20.0]`, `[0.6, 1.0]`, `[0.6, 1.0]`, `[0.1, 10.0]` |

**Compact fallback bounds** (on retry if timeout triggers): narrow `n_estimators` to `[150, 300]`, `max_depth` to `[4, 10]`, `num_leaves` to `[15, 63]`.
