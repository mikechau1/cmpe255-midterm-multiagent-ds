"""SKILL.md parser supporting L1 (frontmatter), L2 (sections), and L3 (references) progressive disclosure."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dsagent.determinism import sha256_file
from dsagent.schemas import SkillRef, SkillSpec

REQUIRED_SECTIONS = (
    "Purpose",
    "Procedure",
    "Rules",
    "Anti-Reward-Hacking Constraints",
    "Inputs",
    "Outputs",
    "Verification Gates",
)


class SkillParseError(ValueError):
    """Raised when a SKILL.md file fails frontmatter or section validation."""


@dataclass
class SkillDoc:
    spec: SkillSpec
    path: Path
    sha256: str
    _raw_body: str = field(repr=False)
    sections: dict[str, str] | None = None
    loaded_references: dict[str, str] = field(default_factory=dict)

    @property
    def l2_loaded(self) -> bool:
        return self.sections is not None

    def load_l2(self) -> dict[str, str]:
        """Progressive disclosure L2: parse markdown ## sections on activation."""
        if self.sections is None:
            self.sections = parse_sections(self._raw_body)
            missing = [s for s in REQUIRED_SECTIONS if s not in self.sections]
            if missing:
                raise SkillParseError(
                    f"Skill '{self.spec.name}' ({self.path}) missing required sections: {missing}"
                )
        return self.sections

    def load_l3(self, rel_path: str) -> str:
        """Progressive disclosure L3: lazily load a declared reference document."""
        if rel_path not in self.spec.references:
            raise SkillParseError(
                f"Reference '{rel_path}' not declared in skill '{self.spec.name}'"
            )
        if rel_path not in self.loaded_references:
            ref_file = (self.path.parent / rel_path).resolve()
            skill_dir = self.path.parent.resolve()
            try:
                ref_file.relative_to(skill_dir)
            except ValueError as exc:
                raise SkillParseError(
                    f"Reference path '{rel_path}' escapes skill directory {skill_dir}"
                ) from exc
            if not ref_file.exists():
                raise SkillParseError(f"Declared reference missing: {ref_file}")
            self.loaded_references[rel_path] = ref_file.read_text(encoding="utf-8")
        return self.loaded_references[rel_path]

    def to_ref(self) -> SkillRef:
        return SkillRef(name=self.spec.name, version=self.spec.version, sha256=self.sha256)

    def procedure_steps(self) -> list[str]:
        sections = self.load_l2()
        proc = sections.get("Procedure", "")
        steps = []
        for line in proc.splitlines():
            m = re.match(r"^\s*\d+\.\s+(.*)$", line)
            if m:
                steps.append(m.group(1).strip())
        return steps


def split_frontmatter(text: str, path: Path) -> tuple[dict[str, Any], str]:
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise SkillParseError(f"{path}: missing YAML frontmatter opening '---'")
    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        raise SkillParseError(f"{path}: missing YAML frontmatter closing '---'")
    fm_raw = normalized[4:end_idx]
    body = normalized[end_idx + 5 :]
    data = yaml.safe_load(fm_raw)
    if not isinstance(data, dict):
        raise SkillParseError(f"{path}: YAML frontmatter must be a mapping")
    return data, body


def parse_sections(body: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current_title: str | None = None
    buf: list[str] = []
    for line in body.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            if current_title is not None:
                sections[current_title] = "\n".join(buf).strip()
            current_title = m.group(1)
            buf = []
        else:
            if current_title is not None:
                buf.append(line)
    if current_title is not None:
        sections[current_title] = "\n".join(buf).strip()
    return sections


def load_skill_l1(skill_md_path: Path) -> SkillDoc:
    """Load only L1 (frontmatter + sha256) without activating L2 sections."""
    text = skill_md_path.read_text(encoding="utf-8")
    fm, body = split_frontmatter(text, skill_md_path)
    spec = SkillSpec.model_validate(fm)
    # Validate section headers exist structurally during validation step while keeping L2 unloaded
    return SkillDoc(
        spec=spec,
        path=skill_md_path.resolve(),
        sha256=sha256_file(skill_md_path),
        _raw_body=body,
        sections=None,
    )
