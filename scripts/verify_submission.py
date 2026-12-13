"""Submission hygiene verifier (`scripts/verify_submission.py`).

Checks:
1. Exactly 13 SKILL.md files strictly inside ./skills (skipping .venv/.git), and zero dsagent skills under ~/.claude/skills.
2. data/raw checksums match.
3. Every tracked repo file is < 50 MB.
4. No secrets, email addresses, or local C:\\Users\\... paths in tracked repo text files.
5. Every local file linked in README.md exists.
6. Optional --check-git verifies clean working tree and public origin visibility.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from dsagent.ds.data import verify_raw_checksums

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_RE = re.compile(r"(?:ghp_|gho_|sk-ant-|sk-proj-|AIza[0-9A-Za-z\-_]{20,})")
USER_PATH_RE = re.compile(r"(?:C:\\\\Users\\\\|C:/Users/|/Users/)[A-Za-z0-9._-]+", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\]\(([^)]+)\)")

SKIP_DIRS = {".git", ".pytest_cache", ".pytest_tmp", "__pycache__", "node_modules", ".venv", "venv", "_build", "_scratch", "video"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify submission hygiene for CMPE 255 midterm.")
    parser.add_argument("--check-git", action="store_true", help="Also verify clean git status & public GitHub remote")
    args = parser.parse_args()

    root = Path.cwd().resolve()
    checks: list[tuple[str, bool, str]] = []

    # 1. No SKILL.md outside ./skills (excluding SKIP_DIRS)
    all_skills = [
        p.resolve()
        for p in root.rglob("SKILL.md")
        if not any(part in SKIP_DIRS for part in p.relative_to(root).parts)
    ]
    skills_root = (root / "skills").resolve()
    outside = [str(p) for p in all_skills if not p.is_relative_to(skills_root)]
    checks.append(("skills_strictly_local", len(all_skills) == 13 and len(outside) == 0, f"count={len(all_skills)}, outside={outside}"))

    # 1b. Confirm none of our 13 skill names were installed into ~/.claude/skills
    claude_skills_dir = Path.home() / ".claude" / "skills"
    our_skill_names = {p.parent.name for p in all_skills}
    leaked_home_skills = (
        sorted(n for n in our_skill_names if (claude_skills_dir / n).exists())
        if claude_skills_dir.exists()
        else []
    )
    checks.append(("no_skills_in_home_claude", len(leaked_home_skills) == 0, f"leaked={leaked_home_skills}"))

    # 2. Checksums match data/raw
    try:
        ck = verify_raw_checksums(root / "data" / "raw")
        checks.append(("raw_data_checksums", True, f"verified {len(ck)} raw files"))
    except Exception as exc:
        checks.append(("raw_data_checksums", False, str(exc)))

    # 3. File size limit (< 50 MB) and no secrets/emails/local user paths in text files
    oversized: list[str] = []
    leaked_secrets: list[str] = []
    leaked_emails: list[str] = []
    leaked_user_paths: list[str] = []
    text_exts = {".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".ps1", ".toml", ".srt"}

    for p in root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if not p.is_file():
            continue
        size_mb = p.stat().st_size / (1024 * 1024)
        if size_mb >= 50.0:
            oversized.append(f"{p.relative_to(root)} ({size_mb:.1f} MB)")
        if p.suffix.lower() in text_exts and p.name != "verify_submission.py":
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            rel = p.relative_to(root).as_posix()
            if SECRET_RE.search(txt):
                leaked_secrets.append(rel)
            if EMAIL_RE.search(txt):
                leaked_emails.append(rel)
            if USER_PATH_RE.search(txt):
                leaked_user_paths.append(rel)

    checks.append(("all_files_under_50mb", len(oversized) == 0, f"oversized={oversized}"))
    checks.append(("no_secrets_in_repo", len(leaked_secrets) == 0, f"files={leaked_secrets}"))
    checks.append(("no_emails_in_repo", len(leaked_emails) == 0, f"files={leaked_emails}"))
    checks.append(("no_local_user_paths_in_repo", len(leaked_user_paths) == 0, f"files={leaked_user_paths}"))

    # 5. README links exist
    readme = root / "README.md"
    if readme.exists():
        missing_links = []
        for match in MD_LINK_RE.finditer(readme.read_text(encoding="utf-8")):
            href = match.group(1).strip()
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = (root / href.split("#")[0]).resolve()
            if not target.exists():
                missing_links.append(href)
        checks.append(("readme_links_valid", len(missing_links) == 0, f"missing={missing_links}"))
    else:
        checks.append(("readme_present", False, "README.md missing"))

    # 6. Optional git checks
    if args.check_git:
        st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        checks.append(("git_clean", st.returncode == 0 and st.stdout.strip() == "", st.stdout.strip() or "clean"))
        vis = subprocess.run(["gh", "repo", "view", "--json", "visibility"], capture_output=True, text=True)
        is_pub = False
        if vis.returncode == 0:
            try:
                is_pub = json.loads(vis.stdout).get("visibility") == "PUBLIC"
            except Exception:
                pass
        checks.append(("github_remote_public", is_pub, vis.stdout.strip() or vis.stderr.strip()))

    all_ok = all(ok for _, ok, _ in checks)
    print(json.dumps({"passed": all_ok, "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks]}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
