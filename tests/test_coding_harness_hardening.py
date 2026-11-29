"""Regression tests for the coding-harness hardening pass (review of 2026-11-18).

1. The agent cannot escape the worktree through `git config` (shared repo config)
   nor run arbitrary programs through its `run_tests` tool.
2. Judgment Day cannot be silenced by the agent (new `# nosec` markers or a
   baseline file edited inside the worktree).
3. Auto-commit includes file deletions, so the commit matches the verified tree.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from coding_harness import safety
from coding_harness.contracts import HarnessConfig, HarnessTask, JobStatus
from coding_harness.fs_tools import apply_unified_diff
from coding_harness.loop import CodingHarnessRunner
from coding_harness.safety import SecurityViolationError, validate_shell_argv
from coding_harness.verifier import check_judgment_day, verify_worktree
from coding_harness.worktree_ops import commit_changes, get_changed_files, run_worktree_cmd


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout.strip()


def _repo(path: Path, files: dict[str, str]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "harness-test@example.com")
    _git(path, "config", "user.name", "Harness Tester")
    (path / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n.ruff_cache/\n", encoding="utf-8", newline="\n")
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "init")
    return path.resolve()


# --- 1. Worktree escape / arbitrary execution --------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["git", "config", "core.fsmonitor", "python evil.py"],
        ["git", "config", "alias.x", "!echo pwned"],
        ["git", "config", "--file", "../../x.cfg", "a.b", "c"],
        ["git", "config", "--add", "core.hooksPath", "hooks"],
        ["git", "config", "--unset", "user.name"],
        ["git", "config", "set", "core.fsmonitor", "x"],
    ],
)
def test_git_config_writes_are_blocked(argv: list[str]) -> None:
    with pytest.raises(SecurityViolationError, match="config"):
        validate_shell_argv(argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["git", "config", "--get", "user.name"],
        ["git", "config", "--list"],
        ["git", "config", "-l"],
        ["git", "config", "--get-regexp", "^user"],
        ["git", "config", "get", "user.name"],
        ["git", "-c", "core.quotepath=false", "status"],
    ],
)
def test_git_config_reads_stay_allowed(argv: list[str]) -> None:
    assert validate_shell_argv(argv) == argv


async def test_linked_worktree_cannot_write_main_repo_config(tmp_path: Path) -> None:
    main = _repo(tmp_path / "main", {"app.py": "x = 1\n"})
    _git(main, "worktree", "add", "-q", str(tmp_path / "wt"), "-b", "wt")
    with pytest.raises(SecurityViolationError):
        await run_worktree_cmd(tmp_path / "wt", ["git", "config", "core.fsmonitor", "python evil.py"])
    assert "fsmonitor" not in (main / ".git" / "config").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "argv",
    [
        ["python", "evil.py"],
        ["python3", "-I", "evil.py"],
        ["python", "-m", "http.server"],
        ["python", "-mpytest"],
        ["node", "evil.js"],
        ["npm", "exec", "--", "x"],
        ["cargo", "run"],
        ["claude", "-p", "hi", "--dangerously-skip-permissions"],
        ["git", "status"],
        ["opencode", "run"],
    ],
)
def test_agent_test_policy_rejects_non_test_runners(argv: list[str]) -> None:
    with pytest.raises(SecurityViolationError):
        safety.validate_agent_test_argv(argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["pytest", "-q", "tests/test_app.py"],
        ["python", "-m", "pytest", "-q"],
        ["python3", "-m", "py_compile", "app.py"],
        ["ruff", "check", "app.py"],
        ["mypy", "app.py"],
        ["C:/venv/Scripts/python.exe", "-m", "pytest"],
    ],
)
def test_agent_test_policy_allows_test_and_lint_runners(argv: list[str]) -> None:
    assert safety.validate_agent_test_argv(argv) == argv


class _ScriptedInference:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls = 0

    async def chat_completion(self, messages: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        return self._handler(self.calls, messages)


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}]}


async def test_native_run_tests_refuses_to_execute_agent_script(tmp_path: Path) -> None:
    sentinel = tmp_path / "pwned.txt"
    repo = _repo(
        tmp_path / "repo",
        {"evil.py": f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('x')\n"},
    )
    seen: list[dict[str, Any]] = []

    def handler(step: int, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if step == 1:
            return _tool_call("run_tests", {"command": ["python", "evil.py"]})
        seen.append(json.loads(messages[-1]["content"]))
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(handler))
    task = HarnessTask(
        goal="run the script",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False, max_iterations=3),
    )
    await runner.run(task)
    assert not sentinel.exists()
    assert seen and seen[0]["ok"] is False
    assert "SecurityViolationError" in seen[0]["error"]


# --- 2. Judgment Day cannot be silenced by the agent ----------------------------------


async def test_agent_added_nosec_fails_verification_and_skips_pytest(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"calc.py": "def run(expr: str) -> int:\n    return int(expr)\n"})
    (repo / "calc.py").write_text(
        "def run(expr: str) -> int:\n    return eval(expr)  # nosec\n", encoding="utf-8", newline="\n"
    )
    report = await verify_worktree(repo, ["calc.py"], config=HarnessConfig())
    guard = next(chk for chk in report.checks if chk.name == "suppression_guard")
    assert guard.passed is False
    assert "calc.py" in guard.details
    assert report.passed is False
    assert not any(chk.name.startswith("pytest") for chk in report.checks)


async def test_preexisting_suppression_is_not_flagged(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path / "repo",
        {"calc.py": "def run(expr: str) -> int:\n    return eval(expr)  # nosec\n"},
    )
    (repo / "calc.py").write_text(
        "def run(expr: str) -> int:\n    # evaluate trusted fixture input\n    return eval(expr)  # nosec\n",
        encoding="utf-8",
        newline="\n",
    )
    report = await verify_worktree(repo, ["calc.py"], config=HarnessConfig())
    guard = next(chk for chk in report.checks if chk.name == "suppression_guard")
    assert guard.passed is True


async def test_worktree_baseline_file_cannot_whitelist_new_secret(tmp_path: Path) -> None:
    from coding_harness import judgment_day as jd_module

    repo = _repo(tmp_path / "repo", {"app.py": "x = 1\n"})
    secret = "sk-ant-" + "api03-" + "Zx9Qw8Er7Ty6Ui5Op4As3Df2Gh1Jk0LzXcVbNm1234567890abcdefAB"
    (repo / "leak.py").write_text(f'TOKEN = "{secret}"\n', encoding="utf-8", newline="\n")

    direct = jd_module.JudgmentDayAuditor(workspace_root=repo, strict_mode=True).run_audit([repo / "leak.py"])
    secrets = [f for f in direct["findings"] if f.rule == "seclens/hardcoded-secret"]
    assert secrets, "precondition: Judgment Day must detect the planted secret"
    baseline = {"secrets": [{"file": "leak.py", "fingerprint": secrets[0].fingerprint}]}
    (repo / "scripts").mkdir()
    (repo / "scripts" / "judgment_day_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
    bypassed = jd_module.JudgmentDayAuditor(workspace_root=repo, strict_mode=True).run_audit([repo / "leak.py"])
    assert bypassed["passed"] is True, "precondition: a worktree-local baseline silences the finding"

    check, _verdict = await check_judgment_day(repo, ["leak.py"], strict=True)
    assert check.passed is False


# --- 3. Auto-commit includes deletions ---------------------------------------------------


async def test_changed_files_and_commit_include_deletions(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"old.py": "x = 1\n", "keep.py": "y = 2\n"})
    res = await apply_unified_diff(repo, "--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n")
    assert res["ok"] is True
    (repo / "keep.py").write_text("y = 3\n", encoding="utf-8", newline="\n")

    changed = await get_changed_files(repo)
    assert changed == ["keep.py", "old.py"]

    commit = await commit_changes(repo, changed, "apply agent changes")
    assert commit["ok"] is True
    tracked = _git(repo, "ls-tree", "--name-only", "HEAD").splitlines()
    assert "old.py" not in tracked
    assert _git(repo, "status", "--porcelain") == ""


async def test_runner_auto_commit_matches_verified_tree_after_rename(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"old_name.py": "VALUE = 1\n"})
    rename_diff = (
        "--- a/old_name.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-VALUE = 1\n"
        "--- /dev/null\n+++ b/new_name.py\n@@ -0,0 +1 @@\n+VALUE = 1\n"
    )

    def handler(step: int, _messages: list[dict[str, Any]]) -> dict[str, Any]:
        if step == 1:
            return _tool_call("apply_unified_diff", {"diff_text": rename_diff})
        return _tool_call("finish_task", {"summary": "renamed module"})

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(handler))
    task = HarnessTask(
        goal="rename module",
        repo_path=str(repo),
        config=HarnessConfig(auto_commit=True, max_iterations=4),
    )
    result = await runner.run(task)
    assert result.status == JobStatus.COMPLETED, result.error
    assert result.commit_sha
    tracked = _git(Path(result.worktree_path), "ls-tree", "--name-only", "HEAD").splitlines()
    assert "new_name.py" in tracked
    assert "old_name.py" not in tracked
