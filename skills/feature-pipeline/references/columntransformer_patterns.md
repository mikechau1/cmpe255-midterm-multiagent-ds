# Leakage-Safe ColumnTransformer Patterns

## Linear Model Preprocessor (`kind="linear"`)
- **Numeric core (`age`, `education-num`, `hours-per-week`)**:
  `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])`
- **Heavy-tailed capital features (`capital-gain`, `capital-loss`)**:
  Stateless `FunctionTransformer` producing `[log1p(x), (x > 0).astype(float)]` followed by `SimpleImputer(strategy="median")` and `StandardScaler()`.
- **Categorical features (`workclass`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`)**:
  `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005, sparse_output=False))])`

## Tree / Gradient Boosting Preprocessor (`kind="tree"`)
- **Numeric + capital features**:
  `Pipeline([("imputer", SimpleImputer(strategy="median"))])` (ensures RandomForest and all boosters receive clean finite arrays with identical fold-safe medians)
- **Categorical features**:
  `Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Missing")), ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1))])`
- **HistGradientBoosting categorical support**:
  Uses `set_output(transform="pandas")` or explicit integer categorical column indices mapped directly from the `ColumnTransformer` output.
