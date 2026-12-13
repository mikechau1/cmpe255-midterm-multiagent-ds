# Stateless Pre-Split Allowlist

Only purely row-wise, zero-parameter operations are permitted prior to `S02_split_seal`:

1. `strip`: Strip leading/trailing whitespace from string fields.
2. `na_map`: Normalize sentinel missing strings (`"?"`, `""`) to `NaN`.
3. `label_map`: Strip trailing `.` from target labels and map `">50K"` -> `1`, `"<=50K"` -> `0`.
4. `dedupe_exact`: Drop exact duplicate rows deterministically (`keep="first"`) so identical observations cannot split across train and hold-out.

**Explicitly forbidden before splitting:**
- Imputation (mean, median, mode, KNN, iterative)
- Scaling or normalization (StandardScaler, MinMaxScaler, RobustScaler)
- Categorical encoding (OneHotEncoder, OrdinalEncoder, TargetEncoder, frequency encoding)
- Feature selection or mutual information screening
- Outlier clipping using dataset quantiles
- Oversampling / SMOTE / undersampling
