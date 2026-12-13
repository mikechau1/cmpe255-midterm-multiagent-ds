"""Generate clean architecture diagram PNG at docs/img/architecture.png using matplotlib."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def draw_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Title banner
    ax.text(
        7.0,
        7.85,
        "Skill-Governed Multi-Agent Data Science Architecture (dsagent)",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#0f2c4c",
    )
    ax.text(
        7.0,
        7.45,
        "Synthesizing K-Dense Stage Loop  |  DS-Agent CBR Memory  |  business-science Specialist Team  |  16 Anti-Reward-Hacking Invariants",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#4a5568",
    )

    def box(x, y, w, h, title, body, fc="#eef5fb", ec="#1f5a8a", title_color="#0f2c4c", lw=1.6):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.0, color="#2d3748")

    # Top control plane
    box(0.4, 5.75, 3.0, 1.35, "Local SKILL.md Registry", "13 project-local ./skills/*/SKILL.md\nL1/L2/L3 progressive disclosure\nTool gating + Gate registry + SHA-256", fc="#fff8eb", ec="#d95f02", title_color="#9c4200")
    box(3.9, 5.75, 3.0, 1.35, "Supervisor & Orchestrator", "Fixed DAG S01 -> S11\nTyped MessageBus + LogicalClock\nPre-registered config_sha256 pin", fc="#eef5fb", ec="#1f5a8a")
    box(7.4, 5.75, 3.0, 1.35, "Planner + CBR Memory", "TF-IDF + Meta-Feature Retrieval\n15 seed + run-learned cases\nStrips holdout_* (No Test Leak)", fc="#eef5fb", ec="#1f5a8a")
    box(10.9, 5.75, 2.7, 1.35, "CriteriaChecker &\nStageReflector", "Runs SKILL.md BLOCK/WARN gates\nVerifies output contracts\nPROCEED / RETRY / HALT", fc="#edf7ed", ec="#2b7a3d", title_color="#1b5e20")

    # Middle specialist pipeline (TrainView Zone vs Sealed Holdout Zone)
    train_zone = patches.FancyBboxPatch(
        (0.35, 2.55), 9.45, 2.75, boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#f7fafc", edgecolor="#3182ce", linewidth=1.4, linestyle="--"
    )
    ax.add_patch(train_zone)
    ax.text(0.55, 5.12, "TRAINVIEW ISOLATION ZONE (Zero Access to Hold-Out Rows)", fontsize=8.8, fontweight="bold", color="#2b6cb0")

    stages_train = [
        (0.55, "S01-S02\nDataAuditor", "Checksum verify\nStateless parse\nStratified 80/20\nSeal Vault"),
        (2.40, "S03\nEDAAgent", "Train-only stats\nMutual Info\n9 Matplotlib\nFigures"),
        (4.25, "S04\nFeatureEng", "ColumnTransformer\nLinear + Tree\nUnivariate AUC\nLeakage Screen"),
        (6.10, "S05-S06\nModeler", "Dummy + LR\nInner-CV Optuna\nRF, HGB, LGBM,\nXGBoost"),
        (7.95, "S07\nEvaluator", "Outer 5-Fold OOF\n9 Metrics + 1-SE\nCalibration\nOOF Threshold"),
    ]
    for i, (sx, st, sb) in enumerate(stages_train):
        box(sx, 2.78, 1.68, 2.1, st, sb, fc="#ffffff", ec="#2b6cb0", lw=1.3)
        if i < len(stages_train) - 1:
            ax.annotate("", xy=(stages_train[i + 1][0] - 0.04, 3.83), xytext=(sx + 1.72, 3.83),
                        arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.6))

    # Sealed Holdout & Final Reporting Zone
    vault_zone = patches.FancyBboxPatch(
        (10.05, 2.55), 3.6, 2.75, boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#fff5f5", edgecolor="#c53030", linewidth=1.6
    )
    ax.add_patch(vault_zone)
    ax.text(10.22, 5.12, "SEALED HOLDOUT ZONE", fontsize=8.8, fontweight="bold", color="#9b2c2c")

    box(10.22, 2.78, 1.55, 2.1, "S09\nHoldoutAgent", "Single-Use Token\nVerify Precommit\nUnseal ONCE\nScore Frozen", fc="#ffffff", ec="#c53030", title_color="#9b2c2c", lw=1.4)
    box(11.95, 2.78, 1.55, 2.1, "S10-S11\nReporter &\nVerifier", "18-Section Report\nArtifact Traced\nCert + Hash\nVerification", fc="#ffffff", ec="#2b7a3d", title_color="#1b5e20", lw=1.4)

    # Bottom Independent Audit & Vault Bar
    box(0.4, 0.45, 5.4, 1.65, "S08 AntiRewardHackingAuditor (Independent Veto Gate)",
        "AST Static Scan (0 violations)  |  Shuffled-Label Negative Control (AUC ~ 0.50)\n"
        "LR Permutation Test (p < 0.05)  |  Fit Fingerprint (X_train stats match)\n"
        "Writes frozen final_pipeline.joblib + cryptographic precommit.json -> Mints Token",
        fc="#fef2f2", ec="#b91c1c", title_color="#7f1d1d", lw=1.8)

    box(6.2, 0.45, 3.6, 1.65, "HoldoutVault + sys.addaudithook",
        "holdout.csv.gz (SHA-256 verified)\n"
        "vault_state.json (atomic read_count == 1)\n"
        "holdout_ledger.jsonl (append-only)\n"
        "Blocks unauthorized open() at runtime",
        fc="#fff8eb", ec="#b7791f", title_color="#744210", lw=1.6)

    box(10.2, 0.45, 3.4, 1.65, "Committed Audit Evidence",
        "agent_trace.json + trace_digest.txt\n"
        "holdout_certificate.json\n"
        "redteam_report.json (6/6 caught)\n"
        "reports/final_report.md + 18 PNGs",
        fc="#edf7ed", ec="#2f855a", title_color="#22543d", lw=1.6)

    # Key connecting arrows
    ax.annotate("", xy=(8.8, 2.75), xytext=(5.85, 2.12), arrowprops=dict(arrowstyle="<-", color="#b91c1c", lw=1.7))
    ax.annotate("", xy=(10.95, 2.75), xytext=(5.85, 1.65), arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.8, connectionstyle="arc3,rad=-0.12"))
    ax.text(8.1, 2.28, "S08 PASS + Precommit -> Token", fontsize=7.8, fontweight="bold", color="#9b2c2c")
    ax.annotate("", xy=(11.92, 3.83), xytext=(11.80, 3.83), arrowprops=dict(arrowstyle="->", color="#2b7a3d", lw=1.6))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture(Path("docs/img/architecture.png"))
    print("Wrote docs/img/architecture.png")
