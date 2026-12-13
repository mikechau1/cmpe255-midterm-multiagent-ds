"""Runtime sys.addaudithook vault guard preventing unauthorized hold-out reads."""

from __future__ import annotations

import contextlib
import contextvars
import os
import sys
from pathlib import Path
from typing import Iterator

VAULT_AUTHORIZED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "DSAGENT_VAULT_AUTHORIZED", default=False
)


class VaultAccessViolation(PermissionError):
    """Raised when code attempts to open a sealed vault file without authorization."""


_HOOK_INSTALLED = False
_GUARDED_DIRS: set[Path] = set()
_VIOLATION_LOG: list[dict[str, str]] = []


def _audit_hook(event: str, args: tuple) -> None:
    if event != "open" or not _GUARDED_DIRS:
        return
    if VAULT_AUTHORIZED.get():
        return
    path_arg = args[0] if args else None
    if not isinstance(path_arg, (str, bytes, os.PathLike)):
        return
    try:
        if isinstance(path_arg, bytes):
            path_str = path_arg.decode("utf-8", errors="ignore")
        else:
            path_str = os.fspath(path_arg)
        resolved = Path(path_str).resolve()
    except Exception:
        return

    for gdir in list(_GUARDED_DIRS):
        try:
            resolved.relative_to(gdir)
        except ValueError:
            continue
        # Allow reading vault_state.json for audit/verify, block holdout data itself
        if resolved.name == "vault_state.json":
            return
        _VIOLATION_LOG.append({"event": event, "path": str(resolved)})
        raise VaultAccessViolation(
            f"Unauthorized attempt to open sealed hold-out vault file: {resolved}"
        )


def install_vault_guard(vault_dir: Path) -> None:
    global _HOOK_INSTALLED
    _GUARDED_DIRS.add(vault_dir.resolve())
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_hook)
        _HOOK_INSTALLED = True


def unregister_vault_guard(vault_dir: Path) -> None:
    _GUARDED_DIRS.discard(vault_dir.resolve())


def get_violation_log() -> list[dict[str, str]]:
    return list(_VIOLATION_LOG)


def clear_violation_log() -> None:
    _VIOLATION_LOG.clear()


@contextlib.contextmanager
def authorized_vault_access() -> Iterator[None]:
    token = VAULT_AUTHORIZED.set(True)
    try:
        yield
    finally:
        VAULT_AUTHORIZED.reset(token)
