# Local `SKILL.md` System Overview

All 13 `SKILL.md` skills reside strictly inside `<project-root>/skills/<skill-name>/SKILL.md` and are **never** installed into `~/.claude` or any global directory.

## Five-Point Runtime Enforcement

1. **Load-Time Validation & Root Confinement (`src/dsagent/skills/registry.py`):**
   - Rejects any skills directory resolving outside `<project-root>/skills`, any symlink, or any path under `~/.claude` / `~/.agents` (`SkillLocationError`).
   - Validates YAML frontmatter against Pydantic `SkillSpec`, verifies all 7 required Markdown body sections, confirms every declared tool exists in `TOOL_REGISTRY` and every gate exists in `GATE_REGISTRY`, verifies all `references/*.md` paths stay inside the skill folder, and checks `requires_skills` is acyclic.
   - Records every skill's SHA-256 in `artifacts/run_manifest.json` and every trace `Message.skill_refs`.
2. **Progressive Disclosure (L1 / L2 / L3):**
   - **L1:** Frontmatter metadata + SHA-256 loaded at startup.
   - **L2:** Markdown `## ` body sections parsed lazily only when a stage activates its skill.
   - **L3:** Reference documents (`references/*.md`) loaded lazily only when requested by planning or retry reflection.
3. **Tool Gating (`Agent.call_tool`):** Every specialist action passes through `call_tool()`, raising `ToolNotPermitted` if a tool is absent from the agent's bound skill `allowed_tools`.
4. **Plan Validation (`validate_plan`):** Rejects plans referencing disallowed tools, omitting declared outputs, or mutating pre-registered experiment fields.
5. **Executable Verification Gates (`CriteriaChecker`) & AST Static Scan (`AntiRewardHackingAuditor`):** Every gate declared in `SKILL.md` executes after the stage, and `forbidden` patterns are audited across `src/dsagent`.

See [`skills/README.md`](../skills/README.md) for the auto-generated skill index with pinned SHA-256 hashes.
