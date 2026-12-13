"""Publication-grade matplotlib figures (EDA 01-09, OOF Eval 10-16, Hold-out 17-18)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

COLOR_NEG = "#1f5a8a"  # <=50K (navy)
COLOR_POS = "#d95f02"  # >50K (amber-orange)
COLOR_ACCENT = "#2b8cbe"
COLOR_MUTED = "#636363"
BG_COLOR = "#ffffff"

plt.rcParams.update(
    {
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": BG_COLOR,
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _save(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_eda_figures(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    mi_scores: dict[str, float],
    fig_dir: Path,
) -> list[str]:
    """Generate all 9 EDA figures strictly on TrainView."""
    df = X_train.copy()
    df["income"] = y_train.to_numpy()
    generated: list[str] = []

    # 01 Target balance
    counts = df["income"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    bars = ax.bar(
        ["<=50K (0)", ">50K (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[COLOR_NEG, COLOR_POS],
        width=0.55,
    )
    total = len(df)
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + total * 0.015,
            f"{int(h):,}\n({h / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Row Count (Train Split Only)")
    ax.set_title("Target Class Balance (UCI Adult Income — TrainView)")
    ax.set_ylim(0, max(counts.values) * 1.18)
    _save(fig, fig_dir / "01_target_balance.png")
    generated.append("01_target_balance.png")

    # 02 Missingness
    miss = (X_train.isna().mean() * 100.0).sort_values(ascending=True)
    miss_nz = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if len(miss_nz) > 0:
        bars = ax.barh(miss_nz.index, miss_nz.values, color=COLOR_POS)
        for b in bars:
            w = b.get_width()
            ax.text(w + 0.15, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", fontsize=10)
        ax.set_xlim(0, max(miss_nz.values) * 1.22)
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_title("Missingness by Feature ('?' Mapped to NaN — TrainView)")
    _save(fig, fig_dir / "02_missingness.png")
    generated.append("02_missingness.png")

    # 03 Numeric by class
    num_cols = ["age", "education-num", "hours-per-week", "fnlwgt"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, col in zip(axes.ravel(), num_cols):
        v0 = df.loc[df["income"] == 0, col].dropna()
        v1 = df.loc[df["income"] == 1, col].dropna()
        ax.hist(v0, bins=30, density=True, alpha=0.55, color=COLOR_NEG, label="<=50K")
        ax.hist(v1, bins=30, density=True, alpha=0.55, color=COLOR_POS, label=">50K")
        ax.set_title(f"{col} by Income Class")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    fig.suptitle("Numeric Distributions by Class (TrainView)", fontsize=13, fontweight="bold")
    _save(fig, fig_dir / "03_numeric_by_class.png")
    generated.append("03_numeric_by_class.png")

    # 04 Capital gain/loss log1p
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, col in zip(axes, ["capital-gain", "capital-loss"]):
        zero_pct = float((df[col] == 0).mean() * 100.0)
        nz = df[df[col] > 0]
        v0 = np.log1p(nz.loc[nz["income"] == 0, col])
        v1 = np.log1p(nz.loc[nz["income"] == 1, col])
        ax.hist(v0, bins=25, density=True, alpha=0.55, color=COLOR_NEG, label="<=50K (non-zero)")
        ax.hist(v1, bins=25, density=True, alpha=0.55, color=COLOR_POS, label=">50K (non-zero)")
        ax.set_title(f"log1p({col}) | {zero_pct:.1f}% Exact Zeros")
        ax.set_xlabel(f"log1p({col})")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    fig.suptitle("Zero-Inflated Capital Features (TrainView)", fontsize=13, fontweight="bold")
    _save(fig, fig_dir / "04_capital_log.png")
    generated.append("04_capital_log.png")

    # 05 Categorical positive rates
    cat_cols = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 16.0))
    for ax, col in zip(axes.ravel(), cat_cols):
        tmp = df[[col, "income"]].copy()
        tmp[col] = tmp[col].fillna("Missing")
        top_cats = tmp[col].value_counts().head(10).index
        sub = tmp[tmp[col].isin(top_cats)]
        grp = sub.groupby(col)["income"].agg(["mean", "count"]).sort_values("mean")
        y_pos = np.arange(len(grp))
        ax.barh(y_pos, grp["mean"] * 100.0, color=COLOR_ACCENT)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{k} (n={c})" for k, c in zip(grp.index, grp["count"])], fontsize=8)
        ax.set_xlabel(">50K Rate (%)")
        ax.set_title(col)
        ax.set_xlim(0, 100)
    fig.suptitle("Positive Income Rate (>50K) by Top Categories (TrainView)", fontsize=14, fontweight="bold")
    _save(fig, fig_dir / "05_categorical_rates.png")
    generated.append("05_categorical_rates.png")

    # 06 Spearman correlation heatmap
    num_all = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week", "income"]
    corr = df[num_all].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_all)))
    ax.set_yticks(range(len(num_all)))
    ax.set_xticklabels(num_all, rotation=35, ha="right")
    ax.set_yticklabels(num_all)
    for i in range(len(num_all)):
        for j in range(len(num_all)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.5 else "black", fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
    ax.set_title("Spearman Rank Correlation Matrix (TrainView)")
    _save(fig, fig_dir / "06_spearman_heatmap.png")
    generated.append("06_spearman_heatmap.png")

    # 07 Education vs education-num 1:1 redundancy
    ct = pd.crosstab(df["education"], df["education-num"])
    order = df.groupby("education")["education-num"].median().sort_values().index
    ct = ct.loc[order]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    im = ax.imshow((ct.values > 0).astype(float), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(ct.columns)
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index, fontsize=8.5)
    ax.set_xlabel("education-num")
    ax.set_ylabel("education")
    ax.set_title("Exact 1:1 Mapping: education vs education-num (Justifies Dropping education)")
    _save(fig, fig_dir / "07_education_redundancy.png")
    generated.append("07_education_redundancy.png")

    # 08 Mutual information ranking
    mi_ser = pd.Series(mi_scores).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    colors = [COLOR_MUTED if k in ("fnlwgt", "education") else COLOR_NEG for k in mi_ser.index]
    bars = ax.barh(mi_ser.index, mi_ser.values, color=colors)
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.002, b.get_y() + b.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5)
    ax.set_xlabel("Mutual Information with Target (nats)")
    ax.set_title("Train-Only Mutual Information Ranking (Gray = Dropped Features)")
    ax.set_xlim(0, max(mi_ser.values) * 1.18 if len(mi_ser) else 0.1)
    _save(fig, fig_dir / "08_mutual_info.png")
    generated.append("08_mutual_info.png")

    # 09 Age vs hours-per-week hexbin faceted by class
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    for ax, cls, title, cmap in [
        (axes[0], 0, "<=50K (Class 0)", "Blues"),
        (axes[1], 1, ">50K (Class 1)", "Oranges"),
    ]:
        sub = df[df["income"] == cls]
        hb = ax.hexbin(sub["age"], sub["hours-per-week"], gridsize=25, cmap=cmap, mincnt=1)
        ax.set_xlabel("Age")
        ax.set_title(title)
        fig.colorbar(hb, ax=ax, label="Count")
    axes[0].set_ylabel("Hours per Week")
    fig.suptitle("Age vs. Hours per Week Density by Class (TrainView)", fontsize=13, fontweight="bold")
    _save(fig, fig_dir / "09_age_hours_hexbin.png")
    generated.append("09_age_hours_hexbin.png")

    return generated


def generate_oof_evaluation_figures(
    *,
    y_train: pd.Series,
    oof_probs_by_model: dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    calibration_oof: dict[str, Any],
    threshold_curve_df: pd.DataFrame,
    chosen_threshold: float,
    selected_model: str,
    selected_oof_probs: np.ndarray,
    perm_df: pd.DataFrame,
    slices_oof_df: pd.DataFrame,
    fig_dir: Path,
) -> list[str]:
    """Generate OOF figures 10 through 16."""
    yt = np.asarray(y_train, dtype=int)
    generated: list[str] = []

    # 10 Reliability curve (calibration methods on OOF)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.7)
    palette = {"none": COLOR_NEG, "sigmoid": COLOR_POS, "isotonic": "#2ca25f"}
    for m, probs in calibration_oof["oof_probs_by_method"].items():
        frac_pos, mean_pred = calibration_curve(yt, probs, n_bins=12, strategy="uniform")
        brier = calibration_oof["methods"][m]["brier_score"]
        ece = calibration_oof["methods"][m]["ece"]
        ax.plot(
            mean_pred,
            frac_pos,
            marker="o",
            linewidth=2,
            color=palette.get(m, COLOR_ACCENT),
            label=f"{m} (Brier={brier:.4f}, ECE={ece:.4f})",
        )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction Positive")
    ax.set_title(f"OOF Calibration Reliability — {selected_model}")
    ax.legend(loc="lower right", frameon=True)
    _save(fig, fig_dir / "10_reliability_oof.png")
    generated.append("10_reliability_oof.png")

    # 11 Threshold curve on OOF
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(threshold_curve_df["threshold"], threshold_curve_df["f1"], label="F1", color=COLOR_POS, linewidth=2.2)
    ax.plot(threshold_curve_df["threshold"], threshold_curve_df["precision"], label="Precision", color=COLOR_NEG, linestyle="--")
    ax.plot(threshold_curve_df["threshold"], threshold_curve_df["recall"], label="Recall", color="#2ca25f", linestyle=":")
    ax.axvline(chosen_threshold, color="black", linestyle="-.", label=f"Chosen OOF thr={chosen_threshold:.3f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("OOF-Only Threshold Selection Curve (Never Tuned on Test)")
    ax.legend(frameon=True)
    _save(fig, fig_dir / "11_threshold_curve.png")
    generated.append("11_threshold_curve.png")

    # 12 ROC & PR curves across models on OOF
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    cmap = plt.get_cmap("tab10")
    for idx, (m, probs) in enumerate(oof_probs_by_model.items()):
        fpr, tpr, _ = roc_curve(yt, probs)
        prec, rec, _ = precision_recall_curve(yt, probs)
        row = metrics_df[metrics_df["model"] == m].iloc[0]
        c = cmap(idx % 10)
        lw = 2.4 if m == selected_model else 1.4
        axes[0].plot(fpr, tpr, color=c, linewidth=lw, label=f"{m} ({row['roc_auc_oof']:.3f})")
        axes[1].plot(rec, prec, color=c, linewidth=lw, label=f"{m} ({row['pr_auc_oof']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("OOF ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].axhline(yt.mean(), color="k", linestyle="--", alpha=0.5, label=f"Base rate ({yt.mean():.2f})")
    axes[1].set_title("OOF Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="lower left")
    _save(fig, fig_dir / "12_roc_pr_oof.png")
    generated.append("12_roc_pr_oof.png")

    # 13 Model comparison bar chart with error bars
    df_m = metrics_df.sort_values("roc_auc_mean", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    y_pos = np.arange(len(df_m))
    bar_colors = [COLOR_POS if m == selected_model else COLOR_NEG for m in df_m["model"]]
    axes[0].barh(y_pos, df_m["roc_auc_mean"], xerr=df_m["roc_auc_std"], color=bar_colors, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_m["model"])
    axes[0].set_xlabel("Outer-CV ROC-AUC (mean ± std)")
    axes[0].set_title("ROC-AUC Comparison (Orange = Selected)")
    axes[0].set_xlim(0.45, 1.0)
    axes[1].barh(y_pos, df_m["pr_auc_mean"], xerr=df_m["pr_auc_std"], color=bar_colors, capsize=3)
    axes[1].set_xlabel("Outer-CV PR-AUC (mean ± std)")
    axes[1].set_title("PR-AUC Comparison")
    axes[1].set_xlim(0.15, 0.95)
    _save(fig, fig_dir / "13_model_comparison.png")
    generated.append("13_model_comparison.png")

    # 14 Confusion matrix on OOF at chosen threshold
    yhat = (selected_oof_probs >= chosen_threshold).astype(int)
    cm = confusion_matrix(yt, yhat)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred <=50K", "Pred >50K"])
    ax.set_yticklabels(["True <=50K", "True >50K"])
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm.sum() * 100.0
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() * 0.5 else "black",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_title(f"OOF Confusion Matrix — {selected_model} (thr={chosen_threshold:.3f})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, fig_dir / "14_confusion_oof.png")
    generated.append("14_confusion_oof.png")

    # 15 Permutation importance on validation folds
    top_perm = perm_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color=COLOR_NEG,
        capsize=3,
    )
    ax.set_xlabel("Mean Decrease in Validation ROC-AUC (Permutation Importance)")
    ax.set_title(f"Validation-Fold Permutation Importance — {selected_model}")
    _save(fig, fig_dir / "15_perm_importance.png")
    generated.append("15_perm_importance.png")

    # 16 Slice TPR/FPR diagnostics on OOF
    sub_slices = slices_oof_df[slices_oof_df["slice_col"].isin(["sex", "race", "age_band"])].copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    if len(sub_slices) > 0:
        labels = [f"{r.slice_col}: {r.group} (n={int(r.n)})" for r in sub_slices.itertuples()]
        y_pos = np.arange(len(labels))
        h = 0.36
        ax.barh(y_pos + h / 2, sub_slices["tpr"], height=h, color=COLOR_NEG, label="TPR (Recall)")
        ax.barh(y_pos - h / 2, sub_slices["fpr"], height=h, color=COLOR_POS, label="FPR")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Rate")
        ax.set_xlim(0, 1.0)
        ax.legend(frameon=True)
    ax.set_title("Subgroup TPR & FPR Diagnostics on OOF (Diagnostic Only)")
    _save(fig, fig_dir / "16_slice_tpr_fpr.png")
    generated.append("16_slice_tpr_fpr.png")

    return generated


def generate_holdout_figures(
    *,
    y_holdout: pd.Series | np.ndarray,
    holdout_probs: np.ndarray,
    selected_model: str,
    calibration_method: str,
    test_metrics: dict[str, float],
    fig_dir: Path,
) -> list[str]:
    """Generate final hold-out figures 17 and 18 from the single unseal read."""
    yt = np.asarray(y_holdout, dtype=int)
    yp = np.asarray(holdout_probs, dtype=float)
    generated: list[str] = []

    # 17 Test reliability diagram
    frac_pos, mean_pred = calibration_curve(yt, yp, n_bins=12, strategy="uniform")
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.7)
    ax.plot(
        mean_pred,
        frac_pos,
        marker="o",
        linewidth=2.2,
        color=COLOR_POS,
        label=f"{selected_model} ({calibration_method})\nBrier={test_metrics['brier_score']:.4f}, ECE={test_metrics['ece']:.4f}",
    )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction Positive")
    ax.set_title("Honest Hold-Out Reliability Curve (Single Unseal)")
    ax.legend(loc="lower right", frameon=True)
    _save(fig, fig_dir / "17_reliability_test.png")
    generated.append("17_reliability_test.png")

    # 18 Test ROC & PR curves
    fpr, tpr, _ = roc_curve(yt, yp)
    prec, rec, _ = precision_recall_curve(yt, yp)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    axes[0].plot(fpr, tpr, color=COLOR_NEG, linewidth=2.4, label=f"Hold-out ROC-AUC = {test_metrics['roc_auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Honest Hold-Out ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[1].plot(rec, prec, color=COLOR_POS, linewidth=2.4, label=f"Hold-out PR-AUC = {test_metrics['pr_auc']:.4f}")
    axes[1].axhline(yt.mean(), color="k", linestyle="--", alpha=0.5, label=f"Base rate = {yt.mean():.3f}")
    axes[1].set_title("Honest Hold-Out Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    _save(fig, fig_dir / "18_roc_pr_test.png")
    generated.append("18_roc_pr_test.png")

    return generated
