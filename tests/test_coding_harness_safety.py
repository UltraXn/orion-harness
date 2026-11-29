from __future__ import annotations

import asyncio
import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from coding_harness import contracts, safety
from coding_harness.contracts import (
    BackendKind,
    CodingBackend,
    EventKind,
    HarnessConfig,
    HarnessEvent,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
    ToolCallRecord,
    ToolResult,
    VerificationCheck,
    VerificationReport,
)
from coding_harness.safety import (
    ALLOWED_BINARIES,
    BLOCKED_GIT_SUBCOMMANDS,
    PROTECTED_FILE_GLOBS,
    PROTECTED_PATH_PARTS,
    SecurityViolationError,
    is_protected_path,
    redact_secrets,
    require_level_zero,
    run_safe_subprocess,
    safe_workspace_path,
    scrub_env,
    truncate_head_tail,
    validate_shell_argv,
)


def test_exports_and_enums() -> None:
    assert contracts.BackendKind is BackendKind
    assert safety.SecurityViolationError is SecurityViolationError
    assert BackendKind.NATIVE.value == "native"
    assert BackendKind.OPENCODE.value == "opencode"
    assert BackendKind.PI.value == "pi"
    assert BackendKind.CLAUDE_CODE.value == "claude_code"

    assert [s.value for s in JobStatus] == [
        "queued",
        "running",
        "paused",
        "completed",
        "failed",
        "aborted",
        "doom_loop",
    ]

    expected_events = {
        "step_start",
        "thought",
        "tool_call",
        "tool_result",
        "verify_result",
        "review_result",
        "checkpoint",
        "status_change",
        "error",
        "done",
    }
    assert {e.value for e in EventKind} == expected_events
    assert all(e.value == e.value.lower() for e in EventKind)


def test_harness_event_and_dataclasses() -> None:
    ev1 = HarnessEvent(kind=EventKind.STEP_START, step=1, message="init")
    ev2 = HarnessEvent(kind=EventKind.DONE, step=2, message="ok")
    ev1.payload["x"] = 1
    assert ev2.payload == {}
    assert ev1.timestamp

    call = ToolCallRecord(tool_call_id="c1", name="read_file", arguments={"path": "a.py"})
    res = ToolResult(tool_call_id=call.tool_call_id, name=call.name, ok=True, output="hi")
    chk = VerificationCheck(name="pytest", passed=True, returncode=0, summary="1 passed")
    rep = VerificationReport(passed=True, checks=[chk], changed_files=["a.py"])
    run_res = HarnessRunResult(
        task_id="t1",
        status=JobStatus.COMPLETED,
        backend=BackendKind.NATIVE,
        verification=rep,
    )
    assert res.truncated is False
    assert run_res.commit_sha is None
    assert run_res.verification is rep


def test_harness_config_validation() -> None:
    cfg = HarnessConfig(backend="opencode")  # type: ignore[arg-type]
    assert cfg.backend is BackendKind.OPENCODE
    assert cfg.auto_commit is False
    assert cfg.max_iterations == 25
    assert cfg.forced_provider == "omniroute"

    HarnessConfig(max_iterations=1, max_doom_repeats=2, max_same_error_retries=1, max_output_chars=256)

    for bad_iters in (0, -1, 26, True, False):
        with pytest.raises(ValueError):
            HarnessConfig(max_iterations=bad_iters)  # type: ignore[arg-type]

    for bad_doom in (0, 1, True):
        with pytest.raises(ValueError):
            HarnessConfig(max_doom_repeats=bad_doom)  # type: ignore[arg-type]

    for bad_retry in (0, -2, False):
        with pytest.raises(ValueError):
            HarnessConfig(max_same_error_retries=bad_retry)  # type: ignore[arg-type]

    for bad_timeout in (0.0, -5.0, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            HarnessConfig(tool_timeout_secs=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            HarnessConfig(cmd_timeout_secs=bad_timeout)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            HarnessConfig(run_timeout_secs=bad_timeout)  # type: ignore[arg-type]

    for bad_chars in (0, 255, True):
        with pytest.raises(ValueError):
            HarnessConfig(max_output_chars=bad_chars)  # type: ignore[arg-type]


def test_harness_task_and_protocol(tmp_path: Path) -> None:
    repo_dir = str(tmp_path / "repo")
    task = HarnessTask(
        goal="fix bug",
        repo_path=repo_dir,
        test_commands=[["pytest", "-q"]],
    )
    assert len(task.task_id) == 12
    assert task.permission_level == 0

    with pytest.raises(ValueError):
        HarnessTask(goal="bad", repo_path=repo_dir, test_commands=["pytest -q"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        HarnessTask(goal="bad", repo_path=repo_dir, test_commands=[[]])
    for bad_goal in ("", "   "):
        with pytest.raises(ValueError):
            HarnessTask(goal=bad_goal, repo_path=repo_dir)
    for bad_repo in ("", "   "):
        with pytest.raises(ValueError):
            HarnessTask(goal="ok", repo_path=bad_repo)
    with pytest.raises(ValueError):
        HarnessTask(goal="ok", repo_path=repo_dir, permission_level=True)  # type: ignore[arg-type]

    class _DummyBackend:
        kind = BackendKind.NATIVE

        async def is_available(self) -> tuple[bool, str]:
            return True, "ok"

        async def execute(
            self,
            task: HarnessTask,
            workdir: Path,
            on_event: Any = None,
            cancel_event: asyncio.Event | None = None,
        ) -> HarnessRunResult:
            return HarnessRunResult(task_id=task.task_id, status=JobStatus.COMPLETED, backend=self.kind)

    assert isinstance(_DummyBackend(), CodingBackend)
    assert not isinstance(object(), CodingBackend)


@pytest.mark.parametrize("bad_level", [1, 2, 3, 4, -1, True, False, "0", None, 0.0])
def test_require_level_zero_rejects_non_zero_and_bool(bad_level: Any) -> None:
    with pytest.raises(SecurityViolationError):
        require_level_zero(bad_level)


def test_require_level_zero_accepts_zero() -> None:
    require_level_zero(0)


def test_is_protected_path_covers_all_sensitive_globs_and_dirs() -> None:
    assert ".git" in PROTECTED_PATH_PARTS
    assert "*.pem" in PROTECTED_FILE_GLOBS

    protected_cases = [
        ".git",
        ".git/config",
        "sub/.GIT/HEAD",
        ".env",
        ".env.local",
        ".env.production",
        ".env.",
        "certs/server.pem",
        "keys/private.key",
        "certs/ca.crt",
        "certs/bundle.p12",
        "certs/bundle.pfx",
        "credentials/service.json",
        "nested/secrets/api.txt",
        "orion-bridge/mcp.json",
        "data/hermes_memory.db",
        "data/hermes_memory.db-wal",
        "data/hermes_memory.db-shm",
        "storage/app.sqlite",
        "storage/app.sqlite3",
        "ssh/id_rsa",
        "ssh/id_ed25519",
        "ssh/id_ecdsa",
        "ssh/id_dsa",
        "certs/key.p8",
        "certs/trust.jks",
        "certs/app.keystore",
        ".npmrc",
        ".pypirc",
        ".netrc",
    ]
    for case in protected_cases:
        assert is_protected_path(Path(case)), f"Expected protected: {case}"

    safe_cases = [
        "src/app.py",
        "tests/test_app.py",
        "docs/env_setup.md",
        "coding_harness/safety.py",
        ".",
    ]
    for case in safe_cases:
        assert not is_protected_path(Path(case)), f"Unexpectedly protected: {case}"


def test_safe_workspace_path_confinement(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "main.py").write_text("print('ok')\n", encoding="utf-8")

    assert safe_workspace_path(ws, "src/main.py") == (ws / "src" / "main.py").resolve()
    assert safe_workspace_path(ws, ".") == ws.resolve()
    assert safe_workspace_path(ws, ws / "src" / "main.py") == (ws / "src" / "main.py").resolve()
    assert safe_workspace_path(ws, "src/../src/main.py") == (ws / "src" / "main.py").resolve()

    for bad in (
        "",
        "   ",
        "src/\x00evil.py",
        "../outside.txt",
        "src/../../outside.txt",
        "/etc/passwd",
        ".env::$DATA",
        "src/foo.py:ads",
    ):
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, bad)

    if os.name == "nt":
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, "C:relative_drive.txt")
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, "\\Windows\\win.ini")
        # Windows ADS and absolute prefix traversal / case-variation bypasses
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, f"{ws}\\src\\main.py::$DATA")
        alt_root = ws.resolve()
        ws_name = alt_root.name
        parent_str = str(alt_root.parent)
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, f"{parent_str}\\other\\..\\{ws_name}\\src\\main.py")
        diff_case_root = str(alt_root).lower() if str(alt_root)[0].isupper() else str(alt_root).upper()
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, f"{diff_case_root}\\.git\\..\\src\\main.py")
        assert safe_workspace_path(ws, f"{diff_case_root}\\src\\main.py") == (ws / "src" / "main.py").resolve()

    for prot in (".git/config", ".env", ".env.prod", "data/app.db", "credentials/key.json", "orion-bridge/cfg.json"):
        with pytest.raises(SecurityViolationError):
            safe_workspace_path(ws, prot)

    assert safe_workspace_path(ws, ".env", allow_protected=True) == (ws / ".env").resolve()
    with pytest.raises(SecurityViolationError):
        safe_workspace_path(ws, "../outside.env", allow_protected=True)


def test_safe_workspace_path_rejects_symlinks_escaping_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("top_secret\n", encoding="utf-8")
    (ws / "inside.txt").write_text("ok\n", encoding="utf-8")

    # Always test intermediate symlink traversal via monkeypatch even if Windows blocks symlink creation
    ws_resolved = ws.resolve()
    outside_resolved = outside.resolve()
    fake_link = ws_resolved / "escape_link"

    orig_is_symlink = Path.is_symlink
    orig_resolve = Path.resolve

    def _mock_is_symlink(self: Path) -> bool:
        if self == fake_link:
            return True
        return orig_is_symlink(self)

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self == fake_link or fake_link in self.parents:
            rel = self.relative_to(fake_link)
            return outside_resolved / rel
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "is_symlink", _mock_is_symlink)
    monkeypatch.setattr(Path, "resolve", _mock_resolve)

    with pytest.raises(SecurityViolationError):
        safe_workspace_path(ws, "escape_link/secret.txt")
    # Even if `..` tries to bounce back inside ws after traversing an escaping symlink
    with pytest.raises(SecurityViolationError):
        safe_workspace_path(ws, "escape_link/../ws/inside.txt")


def test_safe_workspace_path_real_symlink_if_supported(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
    (ws / ".env").write_text("X=1\n", encoding="utf-8")

    link_dir = ws / "out_dir"
    link_prot = ws / "innocent.txt"
    try:
        link_dir.symlink_to(outside, target_is_directory=True)
        link_prot.symlink_to(ws / ".env")
    except OSError:
        pytest.skip("OS privilege does not allow creating symlinks")

    with pytest.raises(SecurityViolationError):
        safe_workspace_path(ws, "out_dir/secret.txt")
    with pytest.raises(SecurityViolationError):
        safe_workspace_path(ws, "out_dir/../inside.txt")
    with pytest.raises(SecurityViolationError):
        safe_workspace_path(ws, "innocent.txt")


def test_redact_secrets_covers_all_token_types() -> None:
    # Build synthetic tokens dynamically so static scanners do not flag test literals
    ant_key = "sk-" + "ant-api03-" + ("a1B2c3D4" * 4)
    oai_key = "sk-" + "proj-" + ("z9Y8x7W6" * 4)
    goo_key = "AI" + "zaSy" + ("AbCdEfGh12345678" * 2) + "9"
    aws_key = "AK" + "IA" + "1234567890ABCDEF"
    gh_key = "gh" + "p_" + ("Ab12Cd34Ef56" * 3)
    slk_key = "xo" + "xb-" + "1234567890-1234567890-abcdef1234"
    dsc_key = "MT" + ("a" * 24) + "." + "AbCdEf" + "." + ("x" * 28)
    pem_hdr = "-----BEGIN " + "RSA PRIVATE KEY-----"
    pem_ftr = "-----END " + "RSA PRIVATE KEY-----"
    pem_blk = f"{pem_hdr}\nMIIEowIBAAKCAQEA1234567890SECRETBODY\n{pem_ftr}"
    bearer = "Authorization: Bearer " + ("jwtHeaderPayloadSig" * 2)
    db_url = "postgresql://" + "admin_user:superPass123" + "@db.internal:5432/prod"

    sample = "\n".join(
        [
            ant_key,
            oai_key,
            goo_key,
            aws_key,
            gh_key,
            slk_key,
            dsc_key,
            pem_blk,
            bearer,
            db_url,
            "clean output line",
        ]
    )

    redacted = redact_secrets(sample)
    for raw_secret in (
        ant_key,
        oai_key,
        goo_key,
        aws_key,
        gh_key,
        slk_key,
        dsc_key,
        "MIIEowIBAAKCAQEA1234567890SECRETBODY",
        "jwtHeaderPayloadSig",
        "superPass123",
    ):
        assert raw_secret not in redacted

    assert "[REDACTED:anthropic_key]" in redacted
    assert "[REDACTED:openai_key]" in redacted
    assert "[REDACTED:google_key]" in redacted
    assert "[REDACTED:aws_key]" in redacted
    assert "[REDACTED:github_token]" in redacted
    assert "[REDACTED:slack_token]" in redacted
    assert "[REDACTED:discord_token]" in redacted
    assert "[REDACTED:pem_private_key]" in redacted
    assert "[REDACTED:bearer]" in redacted
    assert "[REDACTED:db_credentials]" in redacted
    assert "clean output line" in redacted
    assert "@db.internal:5432/prod" in redacted


def test_scrub_env_allowlist_and_denylist() -> None:
    fake_env = {
        "PATH": "/usr/bin",
        "HOME": "/home/orion",
        "GIT_AUTHOR_NAME": "Orion",
        "GIT_AUTHOR_EMAIL": "orion@example.com",
        "OPENAI_API_KEY": "val1",
        "ANTHROPIC_API_KEY": "val2",
        "DISCORD_TOKEN": "val3",
        "DEADMAN_SECRET_KEY": "val4",
        "DB_PASSWORD": "val5",
        "MY_PASSWD": "val6",
        "GCP_CREDENTIAL": "val7",
        "OAUTH_HEADER": "val8",
        "SESSION_COOKIE": "val9",
        "SSH_PRIVATE_KEY": "val10",
        "PG_DSN": "val11",
        "DATABASE_URL": "val12",
        "UNRELATED_CUSTOM_VAR": "drop_me",
    }

    scrubbed = scrub_env(fake_env, extra_allow=["ANTHROPIC_API_KEY"], extra_env={"HARNESS_MODE": "1"})
    assert scrubbed["PATH"] == "/usr/bin"
    assert scrubbed["HOME"] == "/home/orion"
    assert scrubbed["GIT_AUTHOR_NAME"] == "Orion"
    assert scrubbed["GIT_AUTHOR_EMAIL"] == "orion@example.com"
    assert scrubbed["ANTHROPIC_API_KEY"] == "val2"
    assert scrubbed["HARNESS_MODE"] == "1"
    assert scrubbed["PYTHONIOENCODING"] == "utf-8"
    assert scrubbed["PYTHONUTF8"] == "1"

    for stripped in (
        "OPENAI_API_KEY",
        "DISCORD_TOKEN",
        "DEADMAN_SECRET_KEY",
        "DB_PASSWORD",
        "MY_PASSWD",
        "GCP_CREDENTIAL",
        "OAUTH_HEADER",
        "SESSION_COOKIE",
        "SSH_PRIVATE_KEY",
        "PG_DSN",
        "DATABASE_URL",
        "UNRELATED_CUSTOM_VAR",
    ):
        assert stripped not in scrubbed


def test_validate_shell_argv_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "pytest" in ALLOWED_BINARIES
    assert "push" in BLOCKED_GIT_SUBCOMMANDS

    assert validate_shell_argv(["pytest", "-q"]) == ["pytest", "-q"]
    assert validate_shell_argv((sys.executable, "-m", "pytest", "-c", "pyproject.toml")) == [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        "pyproject.toml",
    ]
    assert validate_shell_argv(["python", "-Wignore::DeprecationWarning", "-m", "pytest"]) == [
        "python",
        "-Wignore::DeprecationWarning",
        "-m",
        "pytest",
    ]
    assert validate_shell_argv(["python", "-Xpycache_prefix=/tmp/pyc", "-m", "pytest"]) == [
        "python",
        "-Xpycache_prefix=/tmp/pyc",
        "-m",
        "pytest",
    ]
    assert validate_shell_argv(["C:\\Tools\\GIT.EXE", "-c", "core.quotepath=false", "status"]) == [
        "C:\\Tools\\GIT.EXE",
        "-c",
        "core.quotepath=false",
        "status",
    ]
    assert validate_shell_argv(["git", "-c", "user.name=Orion", "clean", "-n", "-d"]) == [
        "git",
        "-c",
        "user.name=Orion",
        "clean",
        "-n",
        "-d",
    ]
    assert validate_shell_argv(["git", "reset", "--soft", "HEAD~1"]) == ["git", "reset", "--soft", "HEAD~1"]
    assert validate_shell_argv(["node", "--check", "app.js"]) == ["node", "--check", "app.js"]
    assert validate_shell_argv(["node", "app.js", "--print"]) == ["node", "app.js", "--print"]

    for bad_argv in (
        "pytest -q",
        [],
        [""],
        ["pytest", 123],
        ["pytest", "a\x00b"],
        ["bash", "-c", "echo hi"],
        ["powershell.exe", "-Command", "ls"],
        ["python", "-c", "print(1)"],
        ["python3", "-uc", "print(1)"],
        ["node", "-e", "console.log(1)"],
        ["node", "--eval=console.log(1)"],
        ["node", "-p", "1+1"],
        ["node", "--print", "1+1"],
        ["node", "-pe", "1+1"],
        ["node", "-r", "fs", "-e", "1"],
        ["git", "push", "origin", "main"],
        ["git", "-C", ".", "status"],
        ["git", "-C.", "status"],
        ["git", "--git-dir", ".git", "status"],
        ["git", "--git-dir=.git", "status"],
        ["git", "--work-tree=.", "status"],
        ["git", "--exec-path=/evil", "status"],
        ["git", "--config-env=core.pager=EVIL", "status"],
        ["git", "--namespace=ns", "status"],
        ["git", "--super-prefix=sp/", "status"],
        ["git", "-c", "core.pager=sh", "status"],
        ["git", "-c", "diff.external=evil", "diff"],
        ["git", "-c", "alias.x=push", "status"],
        ["git", "-c", "no_equals", "status"],
        ["git", "-c"],
        ["git", "credential-store", "get"],
        ["git", "submodule", "update"],
        ["git", "reset", "--hard", "HEAD"],
        ["git", "clean", "-f"],
        ["git", "clean", "-fdx"],
        ["git", "clean", "-d", "-x"],
        ["git", "clean", "--force"],
        ["git", "config", "--global", "user.name", "x"],
        ["git", "config", "--system", "core.autocrlf", "false"],
    ):
        with pytest.raises(SecurityViolationError):
            validate_shell_argv(bad_argv)  # type: ignore[arg-type]

    assert validate_shell_argv(["python", "-c", "print(1)"], allow_python_inline=True) == [
        "python",
        "-c",
        "print(1)",
    ]

    # Lethal command check via built-in fallback
    lethal_cmd = "rm " + "-rf /"
    with pytest.raises(SecurityViolationError):
        validate_shell_argv(["python", "-c", lethal_cmd], allow_python_inline=True)

    # Reuse tools.is_command_lethal when tools module is loaded
    fake_tools = types.ModuleType("tools")
    fake_tools.is_command_lethal = lambda cmd: "evil_marker" in cmd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tools", fake_tools)
    with pytest.raises(SecurityViolationError):
        validate_shell_argv(["pytest", "-k", "evil_marker"])


def test_truncate_head_tail_behavior() -> None:
    short = "hello world"
    assert truncate_head_tail(short, max_chars=100) == (short, False)
    assert truncate_head_tail("abcde", max_chars=5) == ("abcde", False)

    long_text = ("H" * 1000) + ("M" * 5000) + ("T_END_TRACEBACK" * 100)
    out, truncated = truncate_head_tail(long_text, max_chars=1000)
    assert truncated is True
    assert len(out) <= 1000
    assert out.startswith("HHHH")
    assert out.endswith("T_END_TRACEBACK")
    assert "[truncated " in out

    assert truncate_head_tail("abcdef", max_chars=0) == ("", True)
    tiny, tiny_trunc = truncate_head_tail("a" * 100, max_chars=25)
    assert tiny_trunc is True
    assert len(tiny) <= 25

    with pytest.raises(ValueError):
        truncate_head_tail("abc", max_chars=-1)


async def test_run_safe_subprocess_executes_redacts_truncates_and_scrubs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_val = "sk-" + "ant-api03-" + ("Z9y8X7w6" * 4)
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret_val)

    script = tmp_path / "emit.py"
    script.write_text(
        "import os, sys\n"
        f"print('OUT_TOKEN={secret_val}')\n"
        "print('ENV_LEAK=' + os.environ.get('ANTHROPIC_API_KEY', 'MISSING'))\n"
        "print('X' * 500)\n"
        f"print('ERR_TOKEN={secret_val}', file=sys.stderr)\n",
        encoding="utf-8",
    )

    rc, out, err, trunc = await run_safe_subprocess(
        [sys.executable, str(script)],
        cwd=tmp_path,
        max_output_chars=300,
    )
    assert rc == 0
    assert trunc is True
    assert len(out) <= 300
    assert len(err) <= 300
    assert secret_val not in out
    assert secret_val not in err
    assert "[REDACTED:anthropic_key]" in out or "OUT_TOKEN=" not in out
    assert "[REDACTED:anthropic_key]" in err
    # Verify scrubbed env did not leak ANTHROPIC_API_KEY
    assert "ENV_LEAK=MISSING" in out or "[truncated" in out

    # Also verify non-truncated stdout confirms ENV_LEAK=MISSING & redaction
    rc2, out2, err2, trunc2 = await run_safe_subprocess(
        [sys.executable, str(script)],
        cwd=tmp_path,
        max_output_chars=5000,
    )
    assert rc2 == 0
    assert trunc2 is False
    assert "ENV_LEAK=MISSING" in out2
    assert "[REDACTED:anthropic_key]" in out2
    assert "[REDACTED:anthropic_key]" in err2


async def test_run_safe_subprocess_timeout_and_cancel_event(tmp_path: Path) -> None:
    sleeper = tmp_path / "sleep_forever.py"
    sleeper.write_text(
        "import sys, time\nprint('started', flush=True)\ntime.sleep(30)\n",
        encoding="utf-8",
    )

    with pytest.raises(TimeoutError):
        await run_safe_subprocess([sys.executable, str(sleeper)], cwd=tmp_path, timeout=0.2)

    cancel_ev = asyncio.Event()

    async def _trigger_cancel() -> None:
        await asyncio.sleep(0.15)
        cancel_ev.set()

    trigger = asyncio.create_task(_trigger_cancel())
    try:
        rc, _out, err, _trunc = await run_safe_subprocess(
            [sys.executable, str(sleeper)],
            cwd=tmp_path,
            timeout=10.0,
            cancel_event=cancel_ev,
        )
    finally:
        await trigger

    assert rc != 0
    assert "aborted" in err

    # Pre-set cancel_event returns immediately
    already = asyncio.Event()
    already.set()
    rc_pre, out_pre, err_pre, trunc_pre = await run_safe_subprocess(
        [sys.executable, str(sleeper)],
        cwd=tmp_path,
        cancel_event=already,
    )
    assert rc_pre != 0
    assert out_pre == ""
    assert "cancel_event" in err_pre
    assert trunc_pre is False


async def test_run_safe_subprocess_rejects_disallowed_binary(tmp_path: Path) -> None:
    with pytest.raises(SecurityViolationError):
        await run_safe_subprocess(["bash", "-c", "echo nope"], cwd=tmp_path)


@pytest.mark.parametrize("bad_timeout", [0.0, -1.0, math.nan, math.inf, True, "5"])
async def test_run_safe_subprocess_rejects_invalid_timeout(tmp_path: Path, bad_timeout: Any) -> None:
    with pytest.raises(ValueError):
        await run_safe_subprocess([sys.executable, "--version"], cwd=tmp_path, timeout=bad_timeout)
