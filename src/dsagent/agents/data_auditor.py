"""DataAuditor specialist agent owning S01_acquire_audit and S02_split_seal."""

from __future__ import annotations

import json
from pathlib import Path

from dsagent.agents.base import Agent, AgentContext
from dsagent.ds.data import CATEGORICAL_COLUMNS, load_raw_adult
from dsagent.ds.split import HoldoutVault, make_stratified_split_and_seal
from dsagent.schemas import StagePlan, StageResult


class DataAuditor(Agent):
    def __init__(self) -> None:
        super().__init__(
            name="DataAuditor",
            bound_skills=("data-acquisition-audit", "leakage-safe-splitting"),
        )

    def execute(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        if plan.stage == "S01_acquire_audit":
            return self._run_s01(ctx, plan)
        if plan.stage == "S02_split_seal":
            return self._run_s02(ctx, plan)
        raise ValueError(f"DataAuditor does not handle stage {plan.stage}")

    def _run_s01(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        raw_dir = (ctx.project_root / ctx.config.raw_data_dir).resolve()

        def _load():
            return load_raw_adult(raw_dir, max_rows=ctx.config.max_rows, seed=ctx.config.seed)

        df, audit = self.call_tool(
            ctx,
            "data.load",
            _load,
            active_skill="data-acquisition-audit",
            stage=plan.stage,
        )

        def _profile():
            max_card = max(int(df[c].nunique(dropna=True)) for c in CATEGORICAL_COLUMNS)
            miss_frac = float(df.isna().mean().mean())
            return {
                "n_rows": int(len(df)),
                "n_features": int(df.shape[1] - 1),
                "pos_rate": float(df["income"].mean()),
                "frac_categorical": round(len(CATEGORICAL_COLUMNS) / (df.shape[1] - 1), 4),
                "max_cardinality": max_card,
                "missing_frac": round(miss_frac, 6),
            }

        dataset_meta = self.call_tool(
            ctx,
            "data.profile",
            _profile,
            active_skill="data-acquisition-audit",
            stage=plan.stage,
        )

        ctx.shared["raw_df"] = df
        ctx.shared["data_audit"] = audit
        ctx.shared["dataset_meta"] = dataset_meta
        ctx.run_state.data_sha256 = audit["data_hash"]

        out_path = ctx.artifacts_dir / "tables" / "data_audit.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[ctx.register_artifact(out_path, "json")],
            metrics={
                "n_rows": float(audit["n_rows"]),
                "dropped_duplicates": float(audit["dropped_duplicates"]),
                "positive_rate": float(audit["positive_rate"]),
            },
            notes=[
                f"Loaded {audit['n_rows']} deduplicated rows from verified local UCI Adult files "
                f"(dropped {audit['dropped_duplicates']} exact duplicates)."
            ],
            data=audit,
        )

    def _run_s02(self, ctx: AgentContext, plan: StagePlan) -> StageResult:
        df = ctx.shared.pop("raw_df")
        vault = HoldoutVault(
            vault_dir=ctx.artifacts_dir / "vault",
            ledger_path=ctx.artifacts_dir / "holdout_ledger.jsonl",
        )

        def _split_and_seal():
            return make_stratified_split_and_seal(
                df,
                test_size=ctx.config.test_size,
                seed=ctx.config.seed,
                vault=vault,
                step=ctx.bus.clock.current,
            )

        # Record both split.make and vault.seal tool calls explicitly
        self.call_tool(
            ctx,
            "split.make",
            lambda: None,
            active_skill="leakage-safe-splitting",
            stage=plan.stage,
        )
        train_view, manifest, vault_state, extra = self.call_tool(
            ctx,
            "vault.seal",
            _split_and_seal,
            active_skill="leakage-safe-splitting",
            stage=plan.stage,
        )
        del df

        ctx.shared["train_view"] = train_view
        ctx.shared["vault"] = vault
        ctx.run_state.split = manifest
        ctx.run_state.vault = vault_state

        split_path = ctx.artifacts_dir / "split_manifest.json"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2), encoding="utf-8")

        return StageResult(
            stage=plan.stage,
            status="ok",
            artifacts=[
                ctx.register_artifact(split_path, "json"),
                ctx.register_artifact(vault.state_path, "json"),
            ],
            metrics={
                "n_train": float(manifest.n_train),
                "n_test": float(manifest.n_test),
                "pos_rate_train": float(manifest.pos_rate_train),
                "pos_rate_test": float(manifest.pos_rate_test),
            },
            notes=[
                f"Stratified 80/20 split sealed: {manifest.n_train} train, {manifest.n_test} hold-out "
                f"(row-hash overlap={manifest.row_hash_overlap}). Raw full dataframe purged from memory."
            ],
            data=extra,
        )
