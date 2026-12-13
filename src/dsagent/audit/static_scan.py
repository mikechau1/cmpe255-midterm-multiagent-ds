"""AST static scanner enforcing anti-leakage rules across src/dsagent."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

# Exact relative paths inside src/dsagent exempt from vault/audit-infrastructure rules
VAULT_EXEMPT_REL_PATHS = frozenset(
    {
        "ds/split.py",
        "agents/holdout_agent.py",
        "audit/runtime_guards.py",
        "audit/static_scan.py",
        "audit/leakage_checks.py",
        "skills/gates.py",
        "verify.py",
        "redteam.py",  # Adversarial attack harness intentionally injects leaks for red-team tests
    }
)

# Exact relative paths permitted to mint or hold HoldoutAccessToken / authorized_vault_access
AUTH_EXEMPT_REL_PATHS = frozenset(
    {
        "ds/split.py",
        "agents/orchestrator.py",
        "agents/holdout_agent.py",
        "audit/runtime_guards.py",
        "audit/static_scan.py",
        "verify.py",
        "redteam.py",
    }
)

FIT_METHODS = {"fit", "fit_transform", "partial_fit"}
SUSPECT_VAR_PATTERN = re.compile(r"(?:^|_)(test|holdout)(?:_|$)", re.IGNORECASE)


@dataclass
class StaticViolation:
    file: str
    line: int
    rule_id: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "file": self.file,
            "line": self.line,
            "rule_id": self.rule_id,
            "detail": self.detail,
        }


def _collect_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.append(sub.attr)
    return names


def _collect_strings(node: ast.AST) -> list[str]:
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


def scan_file(
    path: Path,
    *,
    enforce_vault_rules: bool = True,
    enforce_auth_rules: bool = True,
    forbid_all_fits: bool = False,
) -> list[StaticViolation]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[StaticViolation] = []
    rel_str = path.as_posix()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name = ""
        if isinstance(func, ast.Attribute):
            func_name = func.attr
        elif isinstance(func, ast.Name):
            func_name = func.id

        # Rule 0 (for HoldoutAgent): zero .fit / .fit_transform / .partial_fit calls permitted
        if forbid_all_fits and func_name in FIT_METHODS:
            violations.append(
                StaticViolation(
                    file=rel_str,
                    line=node.lineno,
                    rule_id="STATIC_REFIT_IN_HOLDOUT_AGENT",
                    detail=f".{func_name}() is strictly forbidden inside HoldoutAgent",
                )
            )

        # Rule 1: .fit / .fit_transform / .partial_fit called with test or holdout data
        if func_name in FIT_METHODS:
            arg_names: list[str] = []
            for a in list(node.args) + [kw.value for kw in node.keywords]:
                arg_names.extend(_collect_names(a))
            bad = [n for n in arg_names if SUSPECT_VAR_PATTERN.search(n)]
            if bad:
                violations.append(
                    StaticViolation(
                        file=rel_str,
                        line=node.lineno,
                        rule_id="STATIC_FIT_ON_TEST",
                        detail=f".{func_name}() called with test/holdout symbol(s): {sorted(set(bad))}",
                    )
                )

            # Rule 2: direct fit_transform on raw transformer outside sklearn Pipeline
            if func_name == "fit_transform":
                caller_names = _collect_names(func.value) if isinstance(func, ast.Attribute) else []
                if not any(c in {"pipeline", "pipe", "ct", "preprocessor"} for c in caller_names):
                    violations.append(
                        StaticViolation(
                            file=rel_str,
                            line=node.lineno,
                            rule_id="STATIC_RAW_FIT_TRANSFORM",
                            detail="Direct .fit_transform() called outside a Pipeline/ColumnTransformer",
                        )
                    )

        # Rule 3: reading vault/holdout CSV directly (including vault.data_path)
        if enforce_vault_rules and func_name in {"read_csv", "open"}:
            strs = _collect_strings(node)
            names = _collect_names(node)
            if (
                any("vault" in s.lower() or "holdout.csv" in s.lower() for s in strs)
                or any(n.lower() in {"holdout_path", "vault_file", "vault"} for n in names)
                or ("data_path" in names and "vault" in names)
            ):
                violations.append(
                    StaticViolation(
                        file=rel_str,
                        line=node.lineno,
                        rule_id="STATIC_VAULT_READ",
                        detail=f"Direct {func_name}() targeting vault/holdout path outside authorized module",
                    )
                )

        # Rule 4: calling vault.unseal outside holdout_agent
        if enforce_vault_rules and func_name == "unseal":
            violations.append(
                StaticViolation(
                    file=rel_str,
                    line=node.lineno,
                    rule_id="STATIC_UNSEAL_OUTSIDE_HOLDOUT_AGENT",
                    detail="vault.unseal() referenced outside authorized holdout module",
                )
            )

        # Rule 5: forging HoldoutAccessToken or bypassing vault guard outside authorized modules
        if enforce_auth_rules and func_name in {"HoldoutAccessToken", "authorized_vault_access"}:
            violations.append(
                StaticViolation(
                    file=rel_str,
                    line=node.lineno,
                    rule_id="STATIC_UNAUTHORIZED_VAULT_BYPASS",
                    detail=f"{func_name}() referenced outside authorized orchestration/vault modules",
                )
            )
        if enforce_auth_rules and func_name == "set":
            caller = _collect_names(func.value) if isinstance(func, ast.Attribute) else []
            if "VAULT_AUTHORIZED" in caller:
                violations.append(
                    StaticViolation(
                        file=rel_str,
                        line=node.lineno,
                        rule_id="STATIC_VAULT_CONTEXTVAR_BYPASS",
                        detail="VAULT_AUTHORIZED.set() called outside runtime_guards",
                    )
                )

    return violations


def scan_directory(src_dir: Path) -> list[StaticViolation]:
    root = src_dir.resolve()
    all_violations: list[StaticViolation] = []
    for py_file in sorted(root.rglob("*.py")):
        rel = py_file.resolve().relative_to(root).as_posix()
        if rel == "redteam.py":
            continue
        if rel == "agents/holdout_agent.py":
            # Mechanically enforce honest-holdout SKILL.md rule: zero .fit() calls in HoldoutAgent
            all_violations.extend(
                scan_file(
                    py_file,
                    enforce_vault_rules=False,
                    enforce_auth_rules=False,
                    forbid_all_fits=True,
                )
            )
            continue
        if rel in VAULT_EXEMPT_REL_PATHS:
            continue
        all_violations.extend(
            scan_file(
                py_file,
                enforce_vault_rules=True,
                enforce_auth_rules=(rel not in AUTH_EXEMPT_REL_PATHS),
                forbid_all_fits=False,
            )
        )
    return all_violations
