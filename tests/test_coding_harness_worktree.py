from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from coding_harness.safety import SecurityViolationError
from coding_harness.worktree_ops import (
    WorktreeSession,
    apply_patch,
    async_isolated_worktree,
    cleanup_worktree,
    commit_changes,
    create_worktree,
    get_changed_files,
    get_diff,
    get_status,
    run_worktree_cmd,
)


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return res.stdout.strip()


def _init_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "harness-test@example.com")
    _git(repo, "config", "user.name", "Harness Tester")
    (repo / "app.py").write_text("def greet() -> str:\n    return 'hello'\n", encoding="utf-8", newline="\n")
    (repo / "README.md").write_text("# Test Repo\n", encoding="utf-8", newline="\n")
    _git(repo, "add", "app.py", "README.md")
    _git(repo, "commit", "-m", "Initial commit")
    return repo.resolve()


def _path_exists(path: Path) -> bool:
    return path.exists()


@pytest.fixture
def temp_repo(tmp_path: Path) -> Path:
    return _init_repo(tmp_path / "repo")


async def test_create_and_cleanup_worktree_lifecycle(temp_repo: Path) -> None:
    main_branch_before = _git(temp_repo, "rev-parse", "--abbrev-ref", "HEAD")

    session = await create_worktree(temp_repo, "Fix Auth Bug")
    assert isinstance(session, WorktreeSession)
    assert session.created is True
    assert session.repo_path == temp_repo
    assert _path_exists(session.worktree_path)
    assert session.worktree_path.parent == temp_repo / ".worktrees"
    assert session.branch_name.startswith("fix/auto-fix-auth-bug-")
    assert _git(session.worktree_path, "rev-parse", "--abbrev-ref", "HEAD") == session.branch_name
    assert _git(temp_repo, "rev-parse", "--abbrev-ref", "HEAD") == main_branch_before

    exclude_text = (temp_repo / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert ".worktrees" in exclude_text

    cleaned = await cleanup_worktree(session, delete_branch=True)
    assert cleaned is True
    assert not _path_exists(session.worktree_path)
    assert _path_exists(temp_repo)
    assert _git(temp_repo, "branch", "--list", session.branch_name) == ""
    assert str(session.worktree_path) not in _git(temp_repo, "worktree", "list")


async def test_create_worktree_from_worktree_git_file(temp_repo: Path) -> None:
    first = await create_worktree(temp_repo, "outer-wt")
    assert (first.worktree_path / ".git").is_file()
    try:
        nested = await create_worktree(first.worktree_path, "inner-wt")
        try:
            assert nested.worktree_path.exists()
            assert nested.branch_name.startswith("fix/auto-inner-wt-")
        finally:
            await cleanup_worktree(nested, delete_branch=True)
    finally:
        await cleanup_worktree(first, delete_branch=True)


async def test_create_worktree_rejects_invalid_repo_and_unsafe_base_ref(tmp_path: Path, temp_repo: Path) -> None:
    with pytest.raises(ValueError, match="Not a valid git repository"):
        await create_worktree(tmp_path / "not_a_repo", "slug")

    for bad_ref in ("--orphan", "-b", "HEAD --help", "main\x00evil", ""):
        with pytest.raises(SecurityViolationError):
            await create_worktree(temp_repo, "slug", base_ref=bad_ref)


async def test_cleanup_worktree_refuses_deleting_repo_path(temp_repo: Path) -> None:
    bad_session = WorktreeSession(
        repo_path=temp_repo,
        worktree_path=temp_repo,
        branch_name="main",
        base_ref="HEAD",
    )
    with pytest.raises(SecurityViolationError):
        await cleanup_worktree(bad_session, delete_branch=False)
    assert (temp_repo / "app.py").exists()


async def test_async_isolated_worktree_keep_and_error_cleanup(temp_repo: Path) -> None:
    kept_session: WorktreeSession | None = None
    async with async_isolated_worktree(temp_repo, "keep-me", keep_on_success=True) as session:
        kept_session = session
        assert session.worktree_path.exists()
    assert kept_session is not None
    assert kept_session.worktree_path.exists()
    assert _git(temp_repo, "branch", "--list", kept_session.branch_name) != ""
    await cleanup_worktree(kept_session, delete_branch=True)

    disposed_keep_branch: WorktreeSession | None = None
    async with async_isolated_worktree(temp_repo, "drop-keep-branch", keep_on_success=False) as session:
        disposed_keep_branch = session
        assert _path_exists(session.worktree_path)
    assert disposed_keep_branch is not None
    assert not _path_exists(disposed_keep_branch.worktree_path)
    assert _git(temp_repo, "branch", "--list", disposed_keep_branch.branch_name) != ""
    _git(temp_repo, "branch", "-D", disposed_keep_branch.branch_name)

    disposed_drop_branch: WorktreeSession | None = None
    async with async_isolated_worktree(
        temp_repo,
        "drop-branch",
        keep_on_success=False,
        delete_branch_on_cleanup=True,
    ) as session:
        disposed_drop_branch = session
        assert _path_exists(session.worktree_path)
    assert disposed_drop_branch is not None
    assert not _path_exists(disposed_drop_branch.worktree_path)
    assert _git(temp_repo, "branch", "--list", disposed_drop_branch.branch_name) == ""

    err_session: WorktreeSession | None = None
    with pytest.raises(RuntimeError, match="boom"):
        async with async_isolated_worktree(
            temp_repo,
            "error-drop",
            keep_on_success=True,
            delete_branch_on_error=True,
        ) as session:
            err_session = session
            raise RuntimeError("boom")
    assert err_session is not None
    assert not err_session.worktree_path.exists()
    assert _git(temp_repo, "branch", "--list", err_session.branch_name) == ""

    err_keep_branch: WorktreeSession | None = None
    with pytest.raises(RuntimeError, match="boom2"):
        async with async_isolated_worktree(
            temp_repo,
            "error-keep-branch",
            keep_on_success=True,
            delete_branch_on_error=False,
        ) as session:
            err_keep_branch = session
            raise RuntimeError("boom2")
    assert err_keep_branch is not None
    assert not err_keep_branch.worktree_path.exists()
    assert _git(temp_repo, "branch", "--list", err_keep_branch.branch_name) != ""
    await cleanup_worktree(err_keep_branch, delete_branch=True)


async def test_get_status_and_get_changed_files_filters_protected(temp_repo: Path) -> None:
    clean_status = await get_status(temp_repo)
    assert clean_status["branch"] == "main"
    assert clean_status["clean"] is True
    assert clean_status["staged"] == []
    assert clean_status["modified"] == []
    assert clean_status["untracked"] == []
    assert clean_status["deleted"] == []

    (temp_repo / "staged.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    _git(temp_repo, "add", "staged.py")
    (temp_repo / "app.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8", newline="\n")
    (temp_repo / "README.md").unlink()
    (temp_repo / "new_untracked.py").write_text("y = 2\n", encoding="utf-8", newline="\n")
    (temp_repo / "new_pkg" / "sub").mkdir(parents=True, exist_ok=True)
    (temp_repo / "new_pkg" / "mod.py").write_text("z = 3\n", encoding="utf-8", newline="\n")
    (temp_repo / "new_pkg" / "sub" / "helper.py").write_text("w = 4\n", encoding="utf-8", newline="\n")
    (temp_repo / ".env").write_text("API_KEY=supersecretvalue12345\n", encoding="utf-8", newline="\n")

    status = await get_status(temp_repo)
    assert status["clean"] is False
    assert "staged.py" in status["staged"]
    assert "app.py" in status["modified"]
    assert "README.md" in status["deleted"]
    assert "new_untracked.py" in status["untracked"]
    assert "new_pkg/mod.py" in status["untracked"]
    assert "new_pkg/sub/helper.py" in status["untracked"]
    assert ".env" in status["untracked"]

    visible = await get_changed_files(temp_repo)
    assert visible == [
        "README.md",  # deletions are included so auto-commit stages them
        "app.py",
        "new_pkg/mod.py",
        "new_pkg/sub/helper.py",
        "new_untracked.py",
        "staged.py",
    ]
    assert ".env" not in visible

    with_protected = await get_changed_files(temp_repo, include_protected=True)
    assert ".env" in with_protected


async def test_get_diff_redacts_secrets_includes_untracked_and_truncates(temp_repo: Path) -> None:
    fake_openai = "sk-proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    fake_google = "AIzaSy" + "DummyGoogleApiKey12345678901234567"
    (temp_repo / "app.py").write_text(f"TOKEN = '{fake_openai}'\n", encoding="utf-8", newline="\n")
    (temp_repo / "extra.py").write_text(f"NEW_KEY = '{fake_google}'\n", encoding="utf-8")

    diff_text, truncated = await get_diff(temp_repo)
    assert truncated is False
    assert "app.py" in diff_text
    assert "extra.py" in diff_text
    assert fake_openai not in diff_text
    assert fake_google not in diff_text
    assert "[REDACTED:" in diff_text

    short_diff, was_truncated = await get_diff(temp_repo, max_chars=80)
    assert was_truncated is True
    assert len(short_diff) <= 80

    with pytest.raises(SecurityViolationError):
        await get_diff(temp_repo, base_ref="--orphan")


async def test_apply_patch_valid_and_security_rejections(temp_repo: Path, tmp_path: Path) -> None:
    valid_patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet() -> str:\n"
        "-    return 'hello'\n"
        "+    return 'patched'\n"
    )
    res = await apply_patch(temp_repo, valid_patch)
    assert res == {"ok": True, "applied_files": ["app.py"]}
    assert "return 'patched'" in (temp_repo / "app.py").read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        await apply_patch(temp_repo, "   ")

    env_patch = (
        "diff --git a/.env b/.env\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/.env\n"
        "@@ -0,0 +1 @@\n"
        "+SECRET=123456789012\n"
    )
    with pytest.raises(SecurityViolationError):
        await apply_patch(temp_repo, env_patch)
    assert not (temp_repo / ".env").exists()

    zero_hunk_env_patch = "diff --git a/.env b/.env\nnew file mode 100644\nindex 0000000..e69de29\n"
    with pytest.raises(SecurityViolationError):
        await apply_patch(temp_repo, zero_hunk_env_patch)
    assert not (temp_repo / ".env").exists()

    zero_hunk_rename_patch = "diff --git a/app.py b/.env\nsimilarity index 100%\nrename from app.py\nrename to .env\n"
    with pytest.raises(SecurityViolationError):
        await apply_patch(temp_repo, zero_hunk_rename_patch)
    assert not (temp_repo / ".env").exists()

    traversal_patch = (
        "diff --git a/../escape.txt b/../escape.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/../escape.txt\n"
        "@@ -0,0 +1 @@\n"
        "+pwned\n"
    )
    with pytest.raises(SecurityViolationError):
        await apply_patch(temp_repo, traversal_patch)
    assert not (tmp_path / "escape.txt").exists()

    git_patch = "diff --git a/.git/config b/.git/config\n--- a/.git/config\n+++ b/.git/config\n@@ -1 +1 @@\n-x\n+y\n"
    with pytest.raises(SecurityViolationError):
        await apply_patch(temp_repo, git_patch)

    bad_hunk_patch = (
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet() -> str:\n"
        "-    return 'does_not_exist'\n"
        "+    return 'nope'\n"
    )
    fail_res = await apply_patch(temp_repo, bad_hunk_patch)
    assert fail_res["ok"] is False
    assert "git apply --check failed" in fail_res["error"]


async def test_commit_changes_explicit_paths_and_rejections(temp_repo: Path) -> None:
    (temp_repo / "a.py").write_text("a = 1\n", encoding="utf-8", newline="\n")
    (temp_repo / "b.py").write_text("b = 2\n", encoding="utf-8", newline="\n")
    (temp_repo / ".env").write_text("SECRET=abcdef123456\n", encoding="utf-8", newline="\n")

    with pytest.raises(ValueError):
        await commit_changes(temp_repo, [], "msg")
    with pytest.raises(ValueError):
        await commit_changes(temp_repo, "a.py", "msg")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await commit_changes(temp_repo, ["a.py"], "   ")

    (temp_repo / "subdir").mkdir(parents=True, exist_ok=True)
    (temp_repo / "subdir" / "nested.py").write_text("c = 3\n", encoding="utf-8", newline="\n")
    (temp_repo / "subdir" / ".env").write_text("NESTED_SECRET=123456789012\n", encoding="utf-8", newline="\n")

    for bad_path in (".env", ".git/config", "data.db", "../escape.py", ".", "subdir"):
        with pytest.raises(SecurityViolationError):
            await commit_changes(temp_repo, [bad_path], "bad commit")

    res = await commit_changes(temp_repo, ["a.py"], "feat: add a.py", no_verify=True)
    assert res["ok"] is True
    assert res["committed_files"] == ["a.py"]
    assert len(res["commit_sha"]) == 40
    assert _git(temp_repo, "show", "--name-only", "--pretty=format:", res["commit_sha"]).splitlines() == ["a.py"]

    status = await get_status(temp_repo)
    assert "b.py" in status["untracked"]
    assert ".env" in status["untracked"]


async def test_run_worktree_cmd_execution_cancel_and_security(temp_repo: Path) -> None:
    res: dict[str, Any] = await run_worktree_cmd(temp_repo, [sys.executable, "--version"])
    assert res["ok"] is True
    assert res["returncode"] == 0
    assert "Python" in (res["stdout"] or res["stderr"])
    assert res["truncated"] is False

    cancel = asyncio.Event()
    cancel.set()
    aborted = await run_worktree_cmd(temp_repo, ["git", "status"], cancel_event=cancel)
    assert aborted["ok"] is False
    assert aborted["returncode"] == -1
    assert "cancel_event" in aborted["stderr"]

    with pytest.raises(SecurityViolationError):
        await run_worktree_cmd(temp_repo, ["bash", "-c", "echo hi"])
