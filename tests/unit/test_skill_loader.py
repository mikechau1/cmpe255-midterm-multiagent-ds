"""Unit tests for SKILL.md loader, progressive disclosure, validation, and root confinement."""

from __future__ import annotations

from pathlib import Path

import pytest

from dsagent.skills.gates import GATE_REGISTRY
from dsagent.skills.registry import SkillLocationError, SkillRegistry


def test_all_13_skills_validate_and_progressive_disclosure(project_root: Path) -> None:
    reg = SkillRegistry(project_root)
    names = reg.validate_all(set(GATE_REGISTRY.keys()))
    assert len(names) == 13

    # L1 only at startup: L2 sections must not be loaded yet
    doc = reg.get_l1("honest-holdout")
    assert doc.l2_loaded is False

    # Activate L2 lazily
    reg.activate_l2("honest-holdout")
    assert doc.l2_loaded is True
    assert "Anti-Reward-Hacking Constraints" in (doc.sections or {})

    # Activate L3 lazily on a skill with references
    feat_doc = reg.get_l1("feature-pipeline")
    assert feat_doc.loaded_references == {}
    ref_txt = reg.load_l3("feature-pipeline", "references/columntransformer_patterns.md")
    assert "ColumnTransformer" in ref_txt


def test_skill_root_confinement_rejects_outside_and_home_claude(project_root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "skills"
    outside.mkdir()
    with pytest.raises(SkillLocationError):
        SkillRegistry(project_root, skills_dir=outside)

    home_claude_skills = Path.home() / ".claude" / "skills"
    with pytest.raises(SkillLocationError):
        SkillRegistry(project_root, skills_dir=home_claude_skills)
