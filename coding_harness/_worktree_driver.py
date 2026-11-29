"""Isolated Git Worktree lifecycle driver for orion-harness."""

from __future__ import annotations

import logging
import py_compile
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger("orion_harness.worktree_driver")


def _ensure_worktrees_excluded(repo_path: Path) -> None:
    """Ensure .worktrees/ is listed in git local exclude."""
    git_dir = repo_path / ".git"
    if git_dir.is_file():
        try:
            content = git_dir.read_text(encoding="utf-8").strip()
            if content.startswith("gitdir:"):
                raw_path = content.split("gitdir:", 1)[1].strip()
                target = Path(raw_path)
                git_dir = target if target.is_absolute() else (repo_path / target).resolve()
        except Exception as err:
            logger.debug("Could not resolve gitdir: %s", err)
            return

    exclude_file = git_dir / "info" / "exclude"
    try:
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        current = exclude_file.read_text(encoding="utf-8") if exclude_file.exists() else ""
        if ".worktrees" not in current:
            with open(exclude_file, "a", encoding="utf-8") as f:
                f.write("\n.worktrees/\n")
    except Exception as exc:
        logger.debug("Could not write .git/info/exclude: %s", exc)


class GhostContributor:
    """Manages ephemeral Git worktree isolation for autonomous coding runs."""

    def generate_fix_branch_name(self, issue_slug: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", issue_slug.strip().lower()).strip("-")
        uid = uuid.uuid4().hex[:6]
        return f"fix/auto-{slug}-{uid}"

    def validate_patch_code(self, python_code: str) -> bool:
        if not python_code or not python_code.strip():
            return False
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
                tmp.write(python_code)
                tmp_path = Path(tmp.name)
            try:
                py_compile.compile(str(tmp_path), doraise=True)
                return True
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Syntax validation failed: %s", exc)
            return False

    def create_isolated_worktree(
        self,
        repo_path: str | Path,
        issue_slug: str,
        base_ref: str = "HEAD",
    ) -> dict[str, Any]:
        branch_name = self.generate_fix_branch_name(issue_slug)
        repo = Path(repo_path).resolve()

        if not (repo / ".git").exists():
            return {"ok": False, "branch": branch_name, "error": f"Not a valid git repository: {repo_path}"}

        _ensure_worktrees_excluded(repo)
        worktree_dir = repo / ".worktrees" / branch_name.replace("/", "_")
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)

        res = subprocess.run(
            ["git", "worktree", "add", "-b", branch_name, str(worktree_dir), base_ref],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if res.returncode == 0:
            return {"ok": True, "branch": branch_name, "worktree_path": str(worktree_dir)}
        return {"ok": False, "branch": branch_name, "error": (res.stderr or res.stdout).strip()}

    def cleanup_isolated_worktree(
        self,
        repo_path: str | Path,
        worktree_path: str | Path,
        branch_name: str | None = None,
        *,
        delete_branch: bool = True,
    ) -> bool:
        repo = Path(repo_path).resolve()
        wt = Path(worktree_path).resolve()
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=str(repo), capture_output=True, check=False)
        if wt.exists():
            shutil.rmtree(wt, ignore_errors=True)
        subprocess.run(["git", "worktree", "prune"], cwd=str(repo), capture_output=True, check=False)
        if delete_branch and branch_name:
            subprocess.run(["git", "branch", "-D", branch_name], cwd=str(repo), capture_output=True, check=False)
        return True

    @contextmanager
    def ephemeral_worktree(
        self,
        repo_path: str | Path,
        issue_slug: str,
        base_ref: str = "HEAD",
        *,
        delete_branch: bool = True,
    ) -> Generator[dict[str, Any], None, None]:
        info = self.create_isolated_worktree(repo_path, issue_slug, base_ref)
        try:
            yield info
        finally:
            if info.get("ok") and info.get("worktree_path"):
                self.cleanup_isolated_worktree(
                    repo_path,
                    info["worktree_path"],
                    branch_name=info.get("branch"),
                    delete_branch=delete_branch,
                )
