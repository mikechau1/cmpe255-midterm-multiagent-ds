# UCI Adult Income Dataset Schema Reference

| Column | Type | Description | Known Quirks |
|---|---|---|---|
| `age` | numeric (int) | Age in years | Right-skewed, range 17–90 |
| `workclass` | categorical | Employment sector | `?` (~5.7% missing) |
| `fnlwgt` | numeric (int) | Census final sampling weight | Not predictive of individual income (MI ≈ 0); dropped by EDA decision |
| `education` | categorical | Highest education label | Exact 1:1 redundant mapping with `education-num`; dropped by EDA decision |
| `education-num` | numeric (int) | Ordinal years of education (1–16) | Clean ordinal encoding of `education` |
| `marital-status` | categorical | Marital status | Strong predictor; also used in subgroup slice diagnostics |
| `occupation` | categorical | Job role | `?` (~5.7% missing) |
| `relationship` | categorical | Household relationship | Correlated with `marital-status` and `sex` |
| `race` | categorical | Census race category | Sensitive attribute; monitored in fairness slices + ablation |
| `sex` | categorical | Male / Female | Sensitive attribute; monitored in fairness slices + ablation |
| `capital-gain` | numeric (int) | Capital gains reported | Heavy zero inflation (~92% zeros), extreme skew -> `log1p` + indicator |
| `capital-loss` | numeric (int) | Capital losses reported | Heavy zero inflation (~95% zeros), extreme skew -> `log1p` + indicator |
| `hours-per-week` | numeric (int) | Weekly work hours | Spike at 40 hours/week |
| `native-country` | categorical | Country of origin (41 levels) | High cardinality + `?` (~1.8% missing); trap for out-of-fold target encoding leakage |
| `income` | target (binary) | `>50K` -> 1, `<=50K` -> 0 | Trailing `.` stripped from `adult.test`; ~23.9% positive rate |
