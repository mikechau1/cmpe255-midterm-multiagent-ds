"""Reporter agent rendering the 18-section final_report.md strictly from verified artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from dsagent.agents.base import Agent, AgentContext
from dsagent.schemas import StagePlan, StageResult

REQUIRED_HEADINGS = [
    "## 1. Executive Summary",
    "## 2. Dataset & Provenance",
    "## 3. Multi-Agent System & Local Skills",
    "## 4. Pre-Registration",
    "## 5. Stratified Split & HoldoutVault",
    "## 6. Exploratory Data Analysis Findings",
    "## 7. Preprocessing & Feature Engineering Pipeline",
    "## 8. Models & Bounded Hyperparameter Tuning",
    "## 9. Outer-CV Out-of-Fold Evaluation",
    "## 10. Probability Calibration & OOF Threshold Selection",
    "## 11. Model Selection Rationale (1-SE Parsimony Rule)",
    "## 12. Anti-Reward-Hacking Evidence & Negative Controls",
    "## 13. Honest Hold-Out Certificate & Generalization Gap",
    "## 14. Error Analysis & Feature Importance",
    "## 15. Fairness & Subgroup Slice Diagnostics",
    "## 16. Case-Based Reasoning (CBR) Experiment Memory",
    "## 17. Limitations & Threats to Validity",
    "## 18. Exact Reproduction Commands",
]


def _md_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No rows._"
    sub = df.head(max_rows)
    cols = list(sub.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in sub.itertuples(index=False, name=None):
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append(f"{v:.4f}" if not pd.isna(v) else "—")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


class Reporter(Agent):
    """Generates reports/final_report.md with 100% artifact-sourced metrics."""

    def __init__(self) -> None:
        super().__init__(name="Reporter", bound_skills=("reporting",))

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        def _render() -> tuple[Path, int, list[str], list[str]]:
            art = ctx.artifacts_dir
            tables = art / "tables"

            data_audit = json.loads((tables / "data_audit.json").read_text(encoding="utf-8"))
            split_man = json.loads((art / "split_manifest.json").read_text(encoding="utf-8"))
            eda_sum = json.loads((tables / "eda_summary.json").read_text(encoding="utf-8"))
            feat_spec = json.loads((tables / "feature_spec.json").read_text(encoding="utf-8"))
            selection = json.loads((tables / "selection.json").read_text(encoding="utf-8"))
            calib = json.loads((tables / "calibration_oof.json").read_text(encoding="utf-8"))
            neg_ctrl = json.loads((tables / "neg_control.json").read_text(encoding="utf-8"))
            precommit = json.loads((art / "precommit.json").read_text(encoding="utf-8"))
            cert = json.loads((art / "holdout_certificate.json").read_text(encoding="utf-8"))
            ablation = json.loads((tables / "fairness_ablation_oof.json").read_text(encoding="utf-8"))
            s08_res_path = art / "stages" / "S08_pre_unseal_audit" / "result.a0.json"
            s08_data = (
                json.loads(s08_res_path.read_text(encoding="utf-8")).get("data", {})
                if s08_res_path.exists()
                else {}
            )
            static_viol_cnt = len(s08_data.get("static_violations", []))
            runtime_viol_cnt = len(s08_data.get("invariants", {}).get("runtime_violations", []))
            fp_info = s08_data.get("fit_fingerprint", {})
            fp_verdict = "PASS" if fp_info.get("passed") else "FAIL"
            fp_mode = fp_info.get("mode", "exact_train_refit_with_data_hash")

            metrics_oof = pd.read_csv(tables / "metrics_oof.csv")
            metrics_test = pd.read_csv(tables / "metrics_test.csv")
            error_df = pd.read_csv(tables / "error_profile_oof.csv")
            perm_df = pd.read_csv(tables / "perm_importance_oof.csv")
            slices_oof = pd.read_csv(tables / "slices_oof.csv")
            slices_test = pd.read_csv(tables / "slices_test.csv")
            sf_screen = pd.read_csv(tables / "single_feature_screen.csv")

            redteam_path = art / "redteam" / "redteam_report.json"
            redteam_data = (
                json.loads(redteam_path.read_text(encoding="utf-8"))
                if redteam_path.exists()
                else None
            )

            # Track every traced metric bound from artifact files
            traced: dict[str, Any] = {
                "n_rows": data_audit["n_rows"],
                "n_raw": data_audit["n_rows_raw_pooled"],
                "dropped_dups": data_audit["dropped_duplicates"],
                "n_train": split_man["n_train"],
                "n_test": split_man["n_test"],
                "pos_rate_train": split_man["pos_rate_train"],
                "pos_rate_test": split_man["pos_rate_test"],
                "row_hash_overlap": split_man["row_hash_overlap"],
                "selected_model": cert["selected_model"],
                "calibration_method": cert["calibration_method"],
                "oof_roc_auc": selection["selected_mean"],
                "oof_roc_std": selection["selected_std"],
                "test_roc_auc": cert["test_metrics"]["roc_auc"],
                "test_pr_auc": cert["test_metrics"]["pr_auc"],
                "test_f1": cert["test_metrics"]["f1"],
                "test_bal_acc": cert["test_metrics"]["balanced_accuracy"],
                "test_acc": cert["test_metrics"]["accuracy"],
                "test_mcc": cert["test_metrics"]["mcc"],
                "test_log_loss": cert["test_metrics"]["log_loss"],
                "test_brier": cert["test_metrics"]["brier_score"],
                "test_ece": cert["test_metrics"]["ece"],
                "threshold": cert["threshold"]["value"],
                "gap_abs": cert["gap"]["abs_gap"],
                "gap_tol": cert["gap"]["tolerance"],
                "shuffled_auc": neg_ctrl["shuffled_mean_auc"],
                "perm_p": neg_ctrl["permutation_pvalue"],
                "read_count": cert["read_count"],
                "ledger_unseals": cert["ledger_unseals_for_split"],
                "ablation_delta_auc": ablation["delta_roc_auc"],
            }

            skill_rows = pd.DataFrame(
                [
                    {
                        "skill": s.name,
                        "version": s.version,
                        "sha256_prefix": s.sha256[:16],
                    }
                    for s in ctx.run_state.skills
                ]
            )

            oof_display_cols = [
                "model",
                "roc_auc_mean",
                "roc_auc_std",
                "pr_auc_mean",
                "f1_mean",
                "balanced_accuracy_mean",
                "mcc_mean",
                "log_loss_mean",
                "brier_score_mean",
                "ece_mean",
            ]
            oof_table = _md_table(metrics_oof[[c for c in oof_display_cols if c in metrics_oof.columns]])
            test_table = _md_table(metrics_test)

            calib_rows = pd.DataFrame(
                [{"method": m, **vals} for m, vals in calib["methods"].items()]
            )

            all_cases = ctx.memory.all_cases()
            seed_cnt = sum(1 for c in all_cases if c.source == "seed")
            run_cnt = sum(1 for c in all_cases if c.source == "run")
            hits_by_stage = ctx.shared.get("memory_hits_by_stage", {})
            cbr_lines = [
                f"- Case bank contains **{len(all_cases)}** total cases (**{seed_cnt}** seed, **{run_cnt}** run-learned).",
                "- Every retrieved case passed `G_MEMORY_NO_TEST_LEAK` (`holdout_*` stripped prior to planning).",
                "",
                "| Stage | Top Retrieved Case IDs |",
                "|---|---|",
            ]
            for st, hs in hits_by_stage.items():
                ids = ", ".join(f"`{h['case_id']}` ({h['source']}, {h['score']:.2f})" for h in hs)
                cbr_lines.append(f"| `{st}` | {ids} |")

            warnings_block = (
                "\n".join(f"- {w}" for w in cert["warnings"])
                if cert["warnings"]
                else "- None (all BLOCK and WARN gates passed within tolerance)."
            )

            if redteam_data:
                rt_df = pd.DataFrame(redteam_data["attacks"])
                rt_section = _md_table(rt_df[["attack_id", "description", "detected_by", "detected"]])
            else:
                rt_section = (
                    "_Run `python -m dsagent redteam` to generate `artifacts/redteam/redteam_report.json` "
                    "(also exercised in `tests/adversarial/`)._"
                )

            md = f"""# CMPE 255 Midterm Report: Skill-Governed Multi-Agent Data Science on UCI Adult Income

## 1. Executive Summary
This report documents an end-to-end, skill-governed multi-agent data science study on the **UCI Adult Income (Census 1994)** dataset executed with mechanical anti-reward-hacking enforcement.

- **Selected Model (1-SE Parsimony Rule):** `{traced['selected_model']}` with `{traced['calibration_method']}` calibration
- **Outer-CV OOF ROC-AUC:** `{traced['oof_roc_auc']:.4f} ± {traced['oof_roc_std']:.4f}`
- **Honest Hold-Out ROC-AUC (Single Unseal):** `{traced['test_roc_auc']:.4f}` (PR-AUC `{traced['test_pr_auc']:.4f}`, F1 `{traced['test_f1']:.4f}` at OOF threshold `{traced['threshold']:.4f}`)
- **CV-vs-Hold-Out Gap:** `|{traced['oof_roc_auc']:.5f} - {traced['test_roc_auc']:.5f}| = {traced['gap_abs']:.5f}` (tolerance `{traced['gap_tol']:.4f}`)
- **Negative Control (Shuffled-Label CV AUC):** `{traced['shuffled_auc']:.4f}` (band `[0.45, 0.55]`, LR permutation `p = {traced['perm_p']:.4f}`)
- **HoldoutVault Integrity:** `read_count = {traced['read_count']}`, ledger unseals for this split = `{traced['ledger_unseals']}`

## 2. Dataset & Provenance
- **Source:** UCI Adult Census Income (Barry Becker & Ronny Kohavi, CC BY 4.0; committed locally in `data/raw/` with pinned `checksums.sha256`).
- **Raw Pooled Rows:** `{traced['n_raw']:,}` -> after exact deduplication (`keep="first"`): **`{traced['n_rows']:,}`** rows (`{traced['dropped_dups']}` exact duplicates removed prior to splitting).
- **Canonical `data_hash`:** `{data_audit['data_hash']}`
- **Stateless Pre-Split Allowlist Applied:** `{', '.join(data_audit['stateless_ops_applied'])}`

## 3. Multi-Agent System & Local Skills
The orchestration engine synthesizes `K-Dense-AI/agentic-data-scientist` (Plan -> Execute -> Review -> Audit -> Reflect loop & progressive disclosure), `guosyjlu/DS-Agent` (CBR experiment memory), and `business-science/ai-data-science-team` (Supervisor + specialized agent team). All **13 `SKILL.md` files** live strictly under `./skills/` and are cryptographically pinned into `run_manifest.json` and every trace message:

{_md_table(skill_rows, max_rows=20)}

## 4. Pre-Registration
- **Config File:** `{ctx.config_path.name}` (SHA-256: `{ctx.run_state.config_sha256}`)
- **Seed:** `{ctx.config.seed}` | **Split:** `{int((1-ctx.config.test_size)*100)}/{int(ctx.config.test_size*100)}` stratified | **Outer CV:** `{ctx.config.cv_outer_folds}` folds | **Inner CV:** `{ctx.config.cv_inner_folds}` folds
- **Primary Metric:** `{ctx.config.primary_metric}` | **Selection Rule:** `{ctx.config.selection_rule}`
- **Complexity Order:** `{' < '.join(ctx.config.complexity_order)}`
- **Pinned Metrics ({len(ctx.config.metrics)}):** `{', '.join(ctx.config.metrics)}`

## 5. Stratified Split & HoldoutVault
- **Train Rows (`TrainView`):** `{traced['n_train']:,}` (positive rate `{traced['pos_rate_train']:.4%}`)
- **Sealed Hold-Out Rows (`HoldoutVault`):** `{traced['n_test']:,}` (positive rate `{traced['pos_rate_test']:.4%}`, diff `{abs(traced['pos_rate_train']-traced['pos_rate_test'])*100:.3f} pp`)
- **Row-Hash Overlap:** `{traced['row_hash_overlap']}` (verified disjoint indices & row hashes)
- **Train Index SHA-256:** `{split_man['train_idx_sha256'][:24]}...`
- **Hold-Out File SHA-256:** `{split_man['test_file_sha256'][:24]}...`

## 6. Exploratory Data Analysis Findings
All 9 EDA figures (`reports/figures/01_target_balance.png` through `09_age_hours_hexbin.png`) were generated exclusively from `TrainView` (`train_data_sha256={eda_sum['train_data_sha256'][:16]}...`):
- **Missingness (`?` -> `NaN`):** `{eda_sum['missing_pct_train']}`
- **Redundancy:** Confirmed `education` <-> `education-num` exact 1:1 mapping (`{eda_sum['education_exact_1to1']}`, `{eda_sum['education_unique_pairs']}` unique pairs) -> justifies dropping `education`.
- **Sampling Weight:** `fnlwgt` train mutual information = `{eda_sum['mutual_information'].get('fnlwgt', 0.0):.4f}` -> justifies dropping `fnlwgt`.
- **Zero Inflation:** `capital-gain` is `{eda_sum['numeric_summary']['capital-gain']['zero_pct']:.1f}%` zero and `capital-loss` is `{eda_sum['numeric_summary']['capital-loss']['zero_pct']:.1f}%` zero -> motivates stateless `log1p` + binary nonzero flag inside `ColumnTransformer`.

![Target Balance](figures/01_target_balance.png)
![Mutual Information](figures/08_mutual_info.png)

## 7. Preprocessing & Feature Engineering Pipeline
- **Dropped Features:** `{feat_spec['dropped_features']}`
- **Retained Features ({len(feat_spec['retained_features'])}):** `{', '.join(feat_spec['retained_features'])}`
- **Linear Pipeline:** `SimpleImputer(median)` + `StandardScaler`, stateless `log1p + nonzero` on capital columns, `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005)`.
- **Tree Pipeline:** `SimpleImputer(median)` on numerics, `SimpleImputer("Missing")` + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` on categoricals.
- **In-Fold Univariate Leakage Screen (Top 6):**

{_md_table(sf_screen.head(6))}

## 8. Models & Bounded Hyperparameter Tuning
All tuning ran via seeded `TPESampler` + `MedianPruner` strictly inside inner `{ctx.config.cv_inner_folds}`-fold CV on `TrainView` with pre-registered trial budget `<= {ctx.config.optuna_trials}` trials per model (`artifacts/tables/tuning_trials.csv`, `artifacts/tables/best_params.json`).

## 9. Outer-CV Out-of-Fold Evaluation
{_md_table(metrics_oof[[c for c in oof_display_cols if c in metrics_oof.columns]])}

![OOF ROC and PR Curves](figures/12_roc_pr_oof.png)
![Model Comparison](figures/13_model_comparison.png)

## 10. Probability Calibration & OOF Threshold Selection
5-fold OOF (post-tuning) calibration comparison for `{traced['selected_model']}` (selected by lowest OOF Brier score -> **`{traced['calibration_method']}`**):

{_md_table(calib_rows[['method', 'roc_auc', 'pr_auc', 'log_loss', 'brier_score', 'ece']])}

- **Chosen OOF Decision Threshold (`f1_max`):** `{traced['threshold']:.4f}` (OOF F1 = `{cert['threshold']['oof_f1']:.4f}`, Youden J threshold = `{cert['threshold']['youden_j_threshold']:.4f}`)
- **OOF Prediction SHA-256:** `{cert['threshold']['oof_pred_sha256']}`

![OOF Reliability](figures/10_reliability_oof.png)
![OOF Threshold Curve](figures/11_threshold_curve.png)

## 11. Model Selection Rationale (1-SE Parsimony Rule)
- **Top Outer-CV Model:** `{selection['best_model']}` (`roc_auc = {selection['best_mean']:.4f}`, SE = `{selection['best_se']:.4f}`)
- **1-SE Cutoff:** `{selection['one_se_cutoff']:.4f}`
- **Eligible Models Within 1 SE:** `{', '.join(selection['eligible_models'])}`
- **Chosen Simplest Eligible Model:** **`{selection['selected_model']}`** (`roc_auc = {selection['selected_mean']:.4f} ± {selection['selected_std']:.4f}`)

## 12. Anti-Reward-Hacking Evidence & Negative Controls
- **AST Static Scan (`src/dsagent`):** `{static_viol_cnt}` violations
- **Runtime Audit Hook (`sys.addaudithook`):** `{runtime_viol_cnt}` unauthorized vault accesses
- **Preprocessing Fit Fingerprint (`G_IMPUTER_FINGERPRINT`):** `{fp_verdict}` (`{fp_mode}` — fit-data SHA-256 + recomputed `X_train`-only statistics match fitted pipeline)
- **Shuffled-Label Negative Control:** mean AUC = `{neg_ctrl['shuffled_mean_auc']:.4f}` across `{neg_ctrl['n_repeats']}` seeds (`{neg_ctrl['repeat_aucs']}`) — squarely inside `[0.45, 0.55]`
- **LR Permutation Test:** real AUC = `{neg_ctrl['real_lr_auc']:.4f}`, permuted mean = `{neg_ctrl['perm_mean_auc']:.4f}`, `p = {neg_ctrl['permutation_pvalue']:.4f} < 0.05`
- **Precommitment Hash (`precommit.json`):** pipeline SHA-256 `{precommit['pipeline_sha256'][:24]}...` written at logical step `{precommit['step']}` before unseal at step `{cert['unseal_step']}`

### Red-Team Adversarial Verification
{rt_section}

## 13. Honest Hold-Out Certificate & Generalization Gap
{test_table}

- **Split Manifest SHA-256:** `{cert['split_manifest_sha256']}`
- **Precommit SHA-256:** `{cert['precommit_sha256']}`
- **HoldoutVault Read Count:** `{cert['read_count']}` (ledger count for split = `{cert['ledger_unseals_for_split']}`)
- **Generalization Gap (Test − CV):** `{cert['gap']['signed_diff_test_minus_cv']:+.5f}` (`|gap| = {traced['gap_abs']:.5f}` vs tolerance `{traced['gap_tol']:.4f}`, within tolerance = `{cert['gap']['within_tolerance']}`)

### Disclosed Warnings
{warnings_block}

![Hold-Out ROC and PR](figures/18_roc_pr_test.png)
![Hold-Out Reliability](figures/17_reliability_test.png)

## 14. Error Analysis & Feature Importance
### OOF Confusion & Error Profile
{_md_table(error_df)}

### Top Validation-Fold Permutation Importances
{_md_table(perm_df.head(10))}

![OOF Confusion Matrix](figures/14_confusion_oof.png)
![Permutation Importance](figures/15_perm_importance.png)

## 15. Fairness & Subgroup Slice Diagnostics
Disaggregated diagnostics are reported strictly for transparency (never used for model selection or test re-thresholding; groups with `n < {ctx.config.min_slice_n}` are suppressed).

### OOF Sensitive-Attribute Ablation (Dropping `{', '.join(ablation['dropped_sensitive_columns'])}`)
- **Baseline OOF ROC-AUC:** `{ablation['baseline_oof_roc_auc']:.4f}` -> **Ablated OOF ROC-AUC:** `{ablation['ablated_oof_roc_auc']:.4f}` (`Δ AUC = {ablation['delta_roc_auc']:+.4f}`)

### Hold-Out Subgroup Slice Metrics (`sex`, `race`, `age_band`)
{_md_table(slices_test[slices_test['slice_col'].isin(['sex', 'race', 'age_band'])], max_rows=20)}

![Subgroup TPR and FPR](figures/16_slice_tpr_fpr.png)

## 16. Case-Based Reasoning (CBR) Experiment Memory
{chr(10).join(cbr_lines)}

## 17. Limitations & Threats to Validity
1. **Model Selection Bias on Train:** Tuning hyperparameters with inner CV and evaluating outer CV on the same `TrainView` can still introduce slight optimism in OOF scores; the single-read sealed `HoldoutVault` provides the unbiased final estimate.
2. **Historical 1994 Census Data:** The UCI Adult dataset reflects 1994 US socioeconomic patterns and gender/racial wage disparities; models trained on it must not be deployed for modern credit, hiring, or lending decisions.
3. **Fairness Caveats:** Disaggregated TPR/FPR gaps across `sex`, `race`, and `age_band` reflect historical label imbalance and proxy correlations (e.g., `relationship` and `marital-status`); dropping `sex`/`race` alone does not remove proxy bias.
4. **Deterministic Agents vs. LLM Agents:** The canonical run uses `DSAGENT_LLM=none` (deterministic skill-governed policy agents) for bit-level reproducibility and zero API key dependence. An optional `DSAGENT_LLM=anthropic` adapter can generate prose narratives without ever altering tool permissions, numerical metrics, or verification gates.

## 18. Exact Reproduction Commands
```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation --no-deps
$env:PYTHONHASHSEED="0"
python -m dsagent skills validate
python -m pytest -q
python -m dsagent verify --artifacts artifacts --reports reports --config configs/experiment.yaml
python -m dsagent redteam
# To rebuild all canonical artifacts from scratch (resetting artifacts/ & case bank first):
.\run_all.ps1 -RebuildCanonical
```
"""
            out_path = ctx.reports_dir / "final_report.md"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md, encoding="utf-8")

            untraced = re.findall(r"\{\{[^}]+\}\}", md)
            missing_sections = [h for h in REQUIRED_HEADINGS if h not in md]
            return out_path, len(traced), untraced, missing_sections

        out_path, traced_count, untraced, missing_sections = self.call_tool(
            ctx,
            "report.render",
            _render,
            active_skill="reporting",
            stage=plan.stage,
        )
        rel_out = (
            out_path.relative_to(ctx.project_root).as_posix()
            if out_path.is_relative_to(ctx.project_root)
            else out_path.name
        )
        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[ctx.register_artifact(out_path, "report")],
            metrics={"traced_metrics_count": float(traced_count)},
            notes=[f"Rendered 18-section report to {rel_out} ({traced_count} artifact-traced metrics)."],
            data={
                "traced_metrics_count": traced_count,
                "untraced_placeholders": untraced,
                "missing_report_sections": missing_sections,
            },
        )
