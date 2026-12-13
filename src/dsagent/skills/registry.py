"""SkillRegistry with strict project-local root confinement, DAG checks, and tool/gate validation."""

from __future__ import annotations

from pathlib import Path

from dsagent.schemas import SkillRef
from dsagent.skills.loader import REQUIRED_SECTIONS, SkillDoc, SkillParseError, load_skill_l1, parse_sections


class SkillLocationError(PermissionError):
    """Raised when skills reside outside the project-local ./skills directory or use symlinks."""


class SkillValidationError(ValueError):
    """Raised when skills fail dependency, gate, or tool registry validation."""


TOOL_REGISTRY: frozenset[str] = frozenset(
    {
        "route",
        "stage.run",
        "state.commit",
        "memory.retrieve",
        "memory.write",
        "data.load",
        "data.profile",
        "split.make",
        "vault.seal",
        "eda.summary",
        "eda.mutual_info",
        "plots.eda",
        "features.build_preprocessor",
        "features.single_feature_screen",
        "models.train_baselines",
        "tuning.optuna_search",
        "eval.cv_oof",
        "calib.compare",
        "threshold.from_oof",
        "eval.select_model",
        "eval.error_analysis",
        "eval.perm_importance",
        "fairness.slice_metrics",
        "fairness.ablation",
        "audit.run_invariants",
        "audit.static_scan",
        "audit.fit_fingerprint",
        "controls.shuffled_label",
        "controls.permutation_test",
        "precommit.write",
        "vault.unseal",
        "eval.score_frozen",
        "cert.issue",
        "gates.run",
        "report.render",
        "verify.artifacts",
    }
)


class SkillRegistry:
    """Discovers, confines, validates, and progressively discloses local SKILL.md files."""

    def __init__(self, project_root: Path, skills_dir: Path | None = None) -> None:
        self.project_root = project_root.resolve()
        expected_dir = (self.project_root / "skills").resolve()
        candidate = (skills_dir if skills_dir is not None else expected_dir)

        self._assert_confined_dir(candidate, expected_dir)
        self.skills_dir = candidate.resolve()
        self._docs: dict[str, SkillDoc] = {}
        self._discover_l1()

    @staticmethod
    def _assert_confined_dir(candidate: Path, expected_dir: Path) -> None:
        if candidate.is_symlink():
            raise SkillLocationError(f"Skills directory cannot be a symlink: {candidate}")
        resolved = candidate.resolve()
        home_claude = (Path.home() / ".claude").resolve()
        home_agents = (Path.home() / ".agents").resolve()
        for forbidden_root in (home_claude, home_agents):
            try:
                resolved.relative_to(forbidden_root)
                raise SkillLocationError(
                    f"Skills directory must be project-local, not under {forbidden_root}: {resolved}"
                )
            except ValueError:
                pass
        if resolved != expected_dir:
            raise SkillLocationError(
                f"Skills directory must resolve to {expected_dir}, got {resolved}"
            )

    def _discover_l1(self) -> None:
        if not self.skills_dir.exists():
            raise SkillLocationError(f"Local skills directory does not exist: {self.skills_dir}")
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            if skill_md.is_symlink() or skill_md.parent.is_symlink():
                raise SkillLocationError(f"Symlinked skill forbidden: {skill_md}")
            resolved = skill_md.resolve()
            try:
                resolved.relative_to(self.skills_dir)
            except ValueError as exc:
                raise SkillLocationError(
                    f"Skill file escapes local skills directory: {skill_md}"
                ) from exc
            doc = load_skill_l1(resolved)
            if doc.spec.name in self._docs:
                raise SkillValidationError(f"Duplicate skill name: {doc.spec.name}")
            self._docs[doc.spec.name] = doc

    def list_names(self) -> list[str]:
        return sorted(self._docs.keys())

    def get_l1(self, name: str) -> SkillDoc:
        if name not in self._docs:
            raise KeyError(f"Unknown skill: {name}")
        return self._docs[name]

    def activate_l2(self, name: str) -> SkillDoc:
        doc = self.get_l1(name)
        doc.load_l2()
        return doc

    def load_l3(self, name: str, ref_path: str) -> str:
        doc = self.get_l1(name)
        return doc.load_l3(ref_path)

    def all_refs(self) -> list[SkillRef]:
        return [self._docs[k].to_ref() for k in self.list_names()]

    def validate_all(self, gate_ids: set[str] | frozenset[str]) -> list[str]:
        """Validate structure, sections, tools, gates, references, and acyclic dependencies."""
        errors: list[str] = []
        for name, doc in sorted(self._docs.items()):
            # Check sections without marking L2 loaded
            parsed = parse_sections(doc._raw_body)
            missing = [s for s in REQUIRED_SECTIONS if s not in parsed]
            if missing:
                errors.append(f"{name}: missing sections {missing}")

            # Check allowed tools
            for tool in doc.spec.allowed_tools:
                if tool not in TOOL_REGISTRY:
                    errors.append(f"{name}: unknown tool '{tool}'")

            # Check gate IDs
            for g in doc.spec.gates:
                if g.id not in gate_ids:
                    errors.append(f"{name}: unknown gate '{g.id}'")

            # Check requires_skills exist
            for req in doc.spec.requires_skills:
                if req not in self._docs:
                    errors.append(f"{name}: missing required skill '{req}'")

            # Check declared references exist inside skill dir
            for ref in doc.spec.references:
                ref_path = (doc.path.parent / ref).resolve()
                try:
                    ref_path.relative_to(doc.path.parent.resolve())
                except ValueError:
                    errors.append(f"{name}: reference '{ref}' escapes skill dir")
                    continue
                if not ref_path.exists():
                    errors.append(f"{name}: reference file missing '{ref}'")

        # Cycle check on requires_skills
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str) -> None:
            if node in visiting:
                errors.append(f"Cycle detected in requires_skills involving '{node}'")
                return
            if node in visited or node not in self._docs:
                return
            visiting.add(node)
            for dep in self._docs[node].spec.requires_skills:
                dfs(dep)
            visiting.remove(node)
            visited.add(node)

        for name in sorted(self._docs):
            dfs(name)

        if errors:
            raise SkillValidationError("Skill validation failed:\n- " + "\n- ".join(errors))
        return self.list_names()

    def generate_index_markdown(self) -> str:
        lines = [
            "# Local Data Science Skills Index",
            "",
            "All skills are strictly project-local (`./skills/<skill-name>/SKILL.md`) and enforced at runtime by `SkillRegistry`, `Agent.call_tool`, `CriteriaChecker`, and `AntiRewardHackingAuditor`.",
            "",
            "| Skill | Stage | Agent | Version | Gates | SHA-256 (prefix) |",
            "|---|---|---|---|---|---|",
        ]
        for name in self.list_names():
            doc = self._docs[name]
            gates = ", ".join(g.id for g in doc.spec.gates) or "—"
            lines.append(
                f"| [`{name}`](./{name}/SKILL.md) | `{doc.spec.stage}` | `{doc.spec.agent}` | "
                f"`{doc.spec.version}` | `{gates}` | `{doc.sha256[:12]}` |"
            )
        lines.append("")
        return "\n".join(lines)
