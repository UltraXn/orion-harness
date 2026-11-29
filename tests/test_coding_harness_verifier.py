from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from coding_harness.contracts import (
    HarnessConfig,
    HarnessTask,
    MutantResult,
    MutationReport,
    VerificationCheck,
    VerificationReport,
)
from coding_harness.safety import SecurityViolationError
from coding_harness.verifier import (
    _build_odd_receipts,
    _is_non_test_source_py,
    check_adversarial_judge,
    check_ai_review,
    check_diff_mutation,
    check_judgment_day,
    check_py_compile,
    check_pytest,
    check_ruff,
    compute_error_signature,
    discover_related_tests,
    resolve_python_executable,
    stamp_odd_receipts,
    verify_worktree,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _seed_venv_shim(target_root: Path) -> Path:
    """Create a .venv marker pointing to the current test Python or copy-free real repo .venv check."""
    # For tests that actually invoke ruff/pytest, point worktree to a directory whose parent is REPO_ROOT
    # or use sys.executable directly when no .venv exists in tmp_path.
    return target_root


def test_is_non_test_source_py_classification() -> None:
    assert _is_non_test_source_py("coding_harness/asdd/test_author.py") is True
    assert _is_non_test_source_py("tests/test_foo.py") is False
    assert _is_non_test_source_py("pkg/tests/helper.py") is False
    assert _is_non_test_source_py("test_root.py") is False
    assert _is_non_test_source_py("pkg/foo_test.py") is False
    assert _is_non_test_source_py("pkg/conftest.py") is False
    assert _is_non_test_source_py("README.md") is False
    assert _is_non_test_source_py("pyproject.toml") is False


def test_resolve_python_executable_in_workdir_and_worktree(tmp_path: Path) -> None:
    # 1. Fallback to sys.executable when no .venv exists
    plain_dir = tmp_path / "plain_repo"
    plain_dir.mkdir()
    assert resolve_python_executable(plain_dir) == sys.executable

    # 2. Direct .venv in workdir
    direct_repo = tmp_path / "direct_repo"
    win_py = direct_repo / ".venv" / "Scripts" / "python.exe"
    win_py.parent.mkdir(parents=True)
    win_py.write_text("", encoding="utf-8")
    assert Path(resolve_python_executable(direct_repo)) == win_py.resolve()

    # 3. Worktree under <repo>/.worktrees/<name> resolves parent repo's .venv
    parent_repo = tmp_path / "parent_repo"
    parent_win_py = parent_repo / ".venv" / "Scripts" / "python.exe"
    parent_win_py.parent.mkdir(parents=True)
    parent_win_py.write_text("", encoding="utf-8")
    wt = parent_repo / ".worktrees" / "feat-demo"
    wt.mkdir(parents=True)
    assert Path(resolve_python_executable(wt)) == parent_win_py.resolve()

    # 4. POSIX .venv/bin/python also supported
    posix_repo = tmp_path / "posix_repo"
    posix_py = posix_repo / ".venv" / "bin" / "python"
    posix_py.parent.mkdir(parents=True)
    posix_py.write_text("", encoding="utf-8")
    assert Path(resolve_python_executable(posix_repo)) == posix_py.resolve()


def test_compute_error_signature_deterministic_and_normalizes_noise() -> None:
    ok_checks = [
        VerificationCheck(name="py_compile", passed=True, returncode=0, summary="ok"),
        VerificationCheck(name="pytest", passed=True, returncode=0, summary="1 passed in 0.10s"),
    ]
    assert compute_error_signature(ok_checks) is None

    run_a = [
        VerificationCheck(name="py_compile", passed=True, returncode=0, summary="ok"),
        VerificationCheck(
            name="pytest",
            passed=False,
            returncode=1,
            summary="1 failed in 0.14s",
            details=(
                "FAILED tests/test_mod.py::test_calc - AssertionError\n"
                "<Obj at 0x000001A2B3C4D5E6> in /tmp/pytest-of-user/pytest-0/test_a0/mod.py\n"
                "elapsed 123ms\n"
                "line 4\n"
                "middle ignored A at 99.99s\n"
                "middle ignored B\n"
                "middle ignored C\n"
                "E   AssertionError: assert 1 == 2\n"
                "tail 1\n"
                "tail 2\n"
                "tail 3\n"
                "tail 4\n"
            ),
        ),
    ]
    run_b = [
        VerificationCheck(name="py_compile", passed=True, returncode=0, summary="ok"),
        VerificationCheck(
            name="pytest",
            passed=False,
            returncode=1,
            summary="1 failed in 9.87s",
            details=(
                "FAILED tests/test_mod.py::test_calc - AssertionError\n"
                "<Obj at 0xDEADBEEF1234> in /tmp/pytest-of-user/pytest-42/test_b9/mod.py\n"
                "elapsed 4500ms\n"
                "line 4\n"
                "different middle ignored A\n"
                "different middle ignored B\n"
                "different middle ignored C\n"
                "E   AssertionError: assert 1 == 2\n"
                "tail 1\n"
                "tail 2\n"
                "tail 3\n"
                "tail 4\n"
            ),
        ),
    ]
    sig_a = compute_error_signature(run_a)
    sig_b = compute_error_signature(run_b)
    assert sig_a is not None
    assert len(sig_a) == 12
    assert sig_a == sig_b

    run_c = [
        VerificationCheck(
            name="pytest",
            passed=False,
            returncode=1,
            summary="1 failed in 0.14s",
            details="FAILED tests/test_other.py::test_other - ValueError",
        ),
    ]
    sig_c = compute_error_signature(run_c)
    assert sig_c is not None
    assert sig_c != sig_a


def test_compute_error_signature_distinguishes_bottom_assertions() -> None:
    boilerplate_head = (
        "F [100%]\n"
        "================================== FAILURES ===================================\n"
        "_________________________________ test_calc ___________________________________\n"
        "def test_calc() -> None:\n"
        ">       assert calc(2) == expected\n"
    )
    boilerplate_tail = (
        "tests/test_calc.py:12: AssertionError\n"
        "=========================== short test summary info ===========================\n"
        "FAILED tests/test_calc.py::test_calc - AssertionError\n"
        "1 failed in 0.15s\n"
    )
    fail_first = [
        VerificationCheck(
            name="pytest",
            passed=False,
            returncode=1,
            summary="1 failed in 0.15s",
            details=f"{boilerplate_head}E       AssertionError: assert 3 == 4\n{boilerplate_tail}",
        )
    ]
    fail_second = [
        VerificationCheck(
            name="pytest",
            passed=False,
            returncode=1,
            summary="1 failed in 0.22s",
            details=f"{boilerplate_head}E       AssertionError: assert 3 == 99\n{boilerplate_tail}",
        )
    ]
    sig_1 = compute_error_signature(fail_first)
    sig_2 = compute_error_signature(fail_second)
    assert sig_1 is not None
    assert sig_2 is not None
    assert sig_1 != sig_2


def test_discover_related_tests(tmp_path: Path) -> None:
    (tmp_path / "coding_harness").mkdir()
    (tmp_path / "coding_harness" / "safety.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "foo").mkdir()
    (tmp_path / "foo" / "bar.py").write_text("y = 2\n", encoding="utf-8")

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_coding_harness_safety.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tests_dir / "test_safety.py").write_text("def test_b(): pass\n", encoding="utf-8")
    (tests_dir / "test_bar.py").write_text("def test_c(): pass\n", encoding="utf-8")
    (tests_dir / "test_direct.py").write_text("def test_d(): pass\n", encoding="utf-8")

    found = discover_related_tests(
        tmp_path,
        [
            "coding_harness/safety.py",
            "foo/bar.py",
            "tests/test_direct.py",
            "tests/test_missing.py",
            "README.md",
            "../outside/test_evil.py",
        ],
    )
    assert found == [
        "tests/test_bar.py",
        "tests/test_coding_harness_safety.py",
        "tests/test_direct.py",
        "tests/test_safety.py",
    ]


async def test_check_py_compile_passes_and_catches_syntax_error(tmp_path: Path) -> None:
    good = tmp_path / "good.py"
    good.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    skipped = await check_py_compile(tmp_path, ["missing.py", "notes.md"])
    assert skipped.passed is True
    assert skipped.returncode == 0

    ok_chk = await check_py_compile(tmp_path, ["good.py"])
    assert ok_chk.passed is True
    assert ok_chk.returncode == 0

    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")
    bad_chk = await check_py_compile(tmp_path, ["good.py", "broken.py"])
    assert bad_chk.passed is False
    assert bad_chk.returncode == 1
    assert "broken.py" in bad_chk.details


async def test_check_ruff_catches_lint_error(tmp_path: Path) -> None:
    skipped = await check_ruff(tmp_path, ["nonexistent.py"])
    assert skipped.passed is True

    clean = tmp_path / "clean_mod.py"
    clean.write_text("def greet(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")
    ok_chk = await check_ruff(tmp_path, ["clean_mod.py"])
    assert ok_chk.passed is True
    assert ok_chk.returncode == 0

    lint_bad = tmp_path / "lint_bad.py"
    lint_bad.write_text("import os\n\nx = 1\n", encoding="utf-8")
    bad_chk = await check_ruff(tmp_path, ["lint_bad.py"])
    assert bad_chk.passed is False
    assert bad_chk.returncode != 0
    assert "F401" in bad_chk.details or "os" in bad_chk.details


@pytest.mark.timeout(60)
async def test_check_pytest_failure_and_command_rewriting(tmp_path: Path) -> None:
    mod = tmp_path / "calc.py"
    mod.write_text("def mul(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_calc.py"
    test_file.write_text(
        "from calc import mul\n\n\ndef test_mul() -> None:\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )

    skipped = await check_pytest(tmp_path, changed_files=["untested.py"])
    assert len(skipped) == 1
    assert skipped[0].passed is True
    assert "skipped" in skipped[0].summary.lower()

    failed = await check_pytest(tmp_path, changed_files=["calc.py"])
    assert len(failed) == 1
    assert failed[0].passed is False
    assert failed[0].returncode != 0
    sig = compute_error_signature(failed)
    assert sig is not None

    # Explicit test_commands with leading "pytest" rewrites to repo python -m pytest
    explicit_fail = await check_pytest(tmp_path, test_commands=[["pytest", "-q", "tests/test_calc.py"]])
    assert len(explicit_fail) == 1
    assert explicit_fail[0].passed is False


async def test_check_judgment_day_strict_catches_eval_and_sqli(tmp_path: Path) -> None:
    eval_file = tmp_path / "danger_eval.py"
    eval_file.write_text("def run_expr(expr: str) -> object:\n    return eval(expr)\n", encoding="utf-8")

    jd_eval, verdict_eval = await check_judgment_day(tmp_path, ["danger_eval.py"], strict=True)
    assert jd_eval.passed is False
    assert verdict_eval == "BLOCKED"
    assert "seclens/dynamic-code-execution" in jd_eval.details

    sqli_file = tmp_path / "danger_sql.py"
    sqli_file.write_text(
        "import sqlite3\n\n\n"
        "def find_user(name: str) -> list:\n"
        "    conn = sqlite3.connect(':memory:', timeout=30.0)\n"
        "    return conn.execute(f'SELECT * FROM users WHERE name = {name}').fetchall()\n",
        encoding="utf-8",
    )
    jd_sqli, verdict_sqli = await check_judgment_day(tmp_path, ["danger_sql.py"], strict=True)
    assert jd_sqli.passed is False
    assert verdict_sqli == "BLOCKED"
    assert "seclens/sqli-fstring" in jd_sqli.details


async def test_check_ai_review_blocking_nonblocking_and_failsafe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coding_harness.review import runner as ai_runner

    # 1. Empty diff skipped
    chk_empty, blocking_empty = await check_ai_review(tmp_path, "   ")
    assert chk_empty.passed is True
    assert blocking_empty is False

    # 2. Blocking review result
    async def _fake_blocking(**_kwargs: Any) -> SimpleNamespace:
        finding = SimpleNamespace(severity="critical", file_path="a.py", line=10, message="SQL injection risk")
        return SimpleNamespace(
            has_blocking=True,
            counts={"critical": 1, "major": 0, "minor": 0, "nit": 0, "total": 1},
            findings=[finding],
            unreviewed_files=[],
        )

    monkeypatch.setattr(ai_runner, "run_review", _fake_blocking)
    chk_block, blocking = await check_ai_review(tmp_path, "diff --git a/a.py b/a.py\n+bad\n")
    assert blocking is True
    assert chk_block.passed is False
    assert chk_block.returncode == 1
    assert "SQL injection risk" in chk_block.details

    # 3. Non-blocking review result
    async def _fake_nonblocking(**_kwargs: Any) -> SimpleNamespace:
        finding = SimpleNamespace(severity="nit", file_path="a.py", line=2, message="Consider docstring")
        return SimpleNamespace(
            has_blocking=False,
            counts={"critical": 0, "major": 0, "minor": 0, "nit": 1, "total": 1},
            findings=[finding],
            unreviewed_files=[],
        )

    monkeypatch.setattr(ai_runner, "run_review", _fake_nonblocking)
    chk_ok, blocking_ok = await check_ai_review(tmp_path, "diff --git a/a.py b/a.py\n+ok\n")
    assert blocking_ok is False
    assert chk_ok.passed is True
    assert chk_ok.returncode == 0

    # 4. Backend unreachable -> fail-safe without crash
    async def _fake_crash(**_kwargs: Any) -> SimpleNamespace:
        raise ConnectionError("OmniRoute offline")

    monkeypatch.setattr(ai_runner, "run_review", _fake_crash)
    chk_err, blocking_err = await check_ai_review(tmp_path, "diff --git a/a.py b/a.py\n+ok\n")
    assert blocking_err is False
    assert chk_err.passed is True
    assert "unavailable" in chk_err.summary.lower()


async def test_verify_worktree_end_to_end_pass_and_traversal_reject(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_math_ops.py").write_text(
        "from pkg.math_ops import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    task = HarnessTask(
        goal="Verify math_ops",
        repo_path=str(tmp_path),
        config=HarnessConfig(run_ai_review=False),
    )

    report = await verify_worktree(
        tmp_path,
        ["pkg/math_ops.py", "deleted_file.py"],
        task=task,
    )
    assert report.passed is True
    assert report.judgment_day_verdict == "APPROVED"
    assert report.ai_review_blocking is False
    assert report.error_signature is None
    check_names = {c.name for c in report.checks}
    assert {"py_compile", "ruff", "pytest", "judgment_day"} <= check_names

    # Path traversal in changed_files must fail closed
    with pytest.raises(SecurityViolationError):
        await verify_worktree(tmp_path, ["../escape.py"], task=task)


async def test_stamp_odd_receipts_success_and_missing_ledger(tmp_path: Path) -> None:
    missing = tmp_path / "missing.md"
    report = VerificationReport(
        passed=True,
        checks=[
            VerificationCheck(name="py_compile", passed=True, returncode=0, summary="Compiled 1 file"),
            VerificationCheck(name="pytest", passed=True, returncode=0, summary="2 passed in 0.10s"),
            VerificationCheck(name="judgment_day", passed=True, returncode=0, summary="APPROVED"),
        ],
        changed_files=["a.py"],
        judgment_day_verdict="APPROVED",
    )
    assert await stamp_odd_receipts(tmp_path, missing, report) is False

    ledger = tmp_path / "ledger.md"
    ledger.write_text(
        "# ODD Ledger — Demo\n"
        "| Tipo de Recibo | Comando | Resultado | Estado |\n"
        "| :--- | :--- | :--- | :--- |\n"
        "| **Suite de Tests** | `pytest` | Pendiente | ⏳ Pendiente |\n"
        "| **Integridad AST** | `py_compile` | Pendiente | ⏳ Pendiente |\n"
        "| **Judgment Day 3-Lens** | `python sync_oci.py audit` | Pendiente | ⏳ Pendiente |\n",
        encoding="utf-8",
    )
    stamped = await stamp_odd_receipts(tmp_path, ledger, report)
    assert stamped is True
    updated = ledger.read_text(encoding="utf-8")
    assert "✅ APROBADO" in updated
    assert "2 passed in 0.10s" in updated
    assert "Compiled 1 file" in updated
    assert "APPROVED" in updated


async def test_verify_worktree_cancel_event_stops_subprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import coding_harness.verifier as verifier_mod

    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")

    # 1. Direct subprocess cancel
    cancel_sub = asyncio.Event()
    cancel_sub.set()
    chk = await check_ruff(tmp_path, ["ok.py"], cancel_event=cancel_sub)
    assert chk.passed is False
    assert chk.returncode == -1

    # 2. Pre-set cancel_event short-circuits verify_worktree before running any stage
    called: list[str] = []

    async def _fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
        called.append("unexpected")
        raise AssertionError("Should not run after cancel_event")

    monkeypatch.setattr(verifier_mod, "check_py_compile", _fail_if_called)
    report_preset = await verify_worktree(tmp_path, ["ok.py"], cancel_event=cancel_sub)
    assert report_preset.passed is False
    assert [c.name for c in report_preset.checks] == ["cancelled"]
    assert report_preset.judgment_day_verdict == "SKIPPED"
    assert called == []

    # 3. Mid-run cancel_event between stages short-circuits pytest, judgment_day, and ai_review
    monkeypatch.undo()
    mid_cancel = asyncio.Event()
    stages_run: list[str] = []

    async def _ok_compile(_workdir: Path, _files: Any) -> VerificationCheck:
        stages_run.append("py_compile")
        return VerificationCheck(name="py_compile", passed=True, returncode=0, summary="ok")

    async def _cancelling_ruff(_workdir: Path, _files: Any, **_kwargs: Any) -> VerificationCheck:
        stages_run.append("ruff")
        mid_cancel.set()
        return VerificationCheck(name="ruff", passed=True, returncode=0, summary="ok")

    async def _unexpected_stage(*_args: Any, **_kwargs: Any) -> Any:
        stages_run.append("unexpected")
        raise AssertionError("Subsequent stage must not execute after mid-run cancel")

    monkeypatch.setattr(verifier_mod, "check_py_compile", _ok_compile)
    monkeypatch.setattr(verifier_mod, "check_ruff", _cancelling_ruff)
    monkeypatch.setattr(verifier_mod, "check_pytest", _unexpected_stage)
    monkeypatch.setattr(verifier_mod, "check_judgment_day", _unexpected_stage)

    report_mid = await verify_worktree(
        tmp_path,
        ["ok.py"],
        config=HarnessConfig(run_ai_review=True),
        diff_text="diff --git a/ok.py b/ok.py\n+x = 1\n",
        cancel_event=mid_cancel,
    )
    assert report_mid.passed is False
    assert stages_run == ["py_compile", "ruff"]
    assert [c.name for c in report_mid.checks] == ["py_compile", "ruff", "cancelled"]
    assert report_mid.checks[-1].returncode == -1
    assert report_mid.judgment_day_verdict == "SKIPPED"


def test_discover_related_tests_matches_package_and_property_tests_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coding_harness.testing import diff_mutation as diff_mutation_mod

    (tmp_path / "mypkg" / "sub").mkdir(parents=True)
    (tmp_path / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "mypkg" / "sub" / "engine.py").write_text(
        "def calc(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
    )

    tests_dir = tmp_path / "tests"
    prop_dir = tests_dir / "properties"
    prop_dir.mkdir(parents=True)
    (tests_dir / "test_mypkg.py").write_text("def test_pkg(): pass\n", encoding="utf-8")
    (prop_dir / "test_prop_engine.py").write_text(
        "from mypkg.sub.engine import calc\n\ndef test_prop(): assert calc(1) == 2\n",
        encoding="utf-8",
    )

    found = discover_related_tests(tmp_path, ["mypkg/sub/engine.py", "../outside/escape.py"])
    assert found == [
        "tests/properties/test_prop_engine.py",
        "tests/test_mypkg.py",
    ]

    # Candidate traversal returned by discover_bot_tests_by_file must still fail closed
    monkeypatch.setattr(
        diff_mutation_mod,
        "discover_bot_tests_by_file",
        lambda _root, _files: {"mypkg/sub/engine.py": ["../escape/test_evil.py", "tests/test_mypkg.py"]},
    )
    safe_found = discover_related_tests(tmp_path, ["mypkg/sub/engine.py"])
    assert safe_found == ["tests/test_mypkg.py"]


async def test_check_diff_mutation_skip_pass_fail_and_test_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coding_harness import mutation as mutation_mod

    # 1. Skips cleanly when only test or non-python files are changed
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_only.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    chk_skip, score_skip = await check_diff_mutation(tmp_path, ["tests/test_only.py", "README.md"])
    assert chk_skip.passed is True
    assert chk_skip.returncode == 0
    assert score_skip is None

    # 2. Discovers related tests and builds [py_exe, "-m", "pytest", "-q", *discovered] when test_commands=()
    (tmp_path / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add(): assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    captured_calls: list[dict[str, Any]] = []

    async def _fake_pass_mutation(
        worktree: Path,
        changed_files: list[str],
        test_commands: list[list[str]] | list[str],
        **kwargs: Any,
    ) -> MutationReport:
        captured_calls.append(
            {
                "worktree": worktree,
                "changed_files": changed_files,
                "test_commands": test_commands,
                **kwargs,
            }
        )
        return MutationReport(
            total_mutants=6,
            killed_mutants=5,
            survived_mutants=1,
            timeout_mutants=0,
            score=5 / 6,
            results=[
                MutantResult(
                    mutant_id="calc.py:2:0:Add->Sub",
                    file_path="calc.py",
                    line_no=2,
                    operator="Add->Sub",
                    status="survived",
                )
            ],
            gate_enforced=True,
            passed=True,
            threshold=0.80,
        )

    monkeypatch.setattr(mutation_mod, "run_mutation_analysis", _fake_pass_mutation)
    chk_pass, score_pass = await check_diff_mutation(tmp_path, ["calc.py", "tests/test_calc.py"])
    assert chk_pass.passed is True
    assert chk_pass.returncode == 0
    assert score_pass == pytest.approx(5 / 6)
    assert len(captured_calls) == 1
    assert captured_calls[0]["changed_files"] == ["calc.py"]
    assert len(captured_calls[0]["test_commands"]) == 1
    argv = captured_calls[0]["test_commands"][0]
    assert argv[1:4] == ["-m", "pytest", "-q"]
    assert "tests/test_calc.py" in argv[4:]

    # 3. Fails closed when gate_enforced and not passed
    async def _fake_fail_mutation(*_args: Any, **_kwargs: Any) -> MutationReport:
        return MutationReport(
            total_mutants=5,
            killed_mutants=2,
            survived_mutants=3,
            timeout_mutants=0,
            score=0.40,
            results=[
                MutantResult(
                    mutant_id="calc.py:2:0:Add->Sub",
                    file_path="calc.py",
                    line_no=2,
                    operator="Add->Sub",
                    status="survived",
                    error_message="test missed boundary",
                )
            ],
            gate_enforced=True,
            passed=False,
            threshold=0.80,
        )

    monkeypatch.setattr(mutation_mod, "run_mutation_analysis", _fake_fail_mutation)
    chk_fail, score_fail = await check_diff_mutation(
        tmp_path, ["calc.py"], test_commands=[["pytest", "-q", "tests/test_calc.py"]]
    )
    assert chk_fail.passed is False
    assert chk_fail.returncode == 1
    assert score_fail == pytest.approx(0.40)
    assert "[SURVIVED] calc.py:2 Add->Sub" in chk_fail.details


async def test_check_adversarial_judge_skip_failsafe_default_backends_and_fake_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from coding_harness.review import backends as ai_backends
    from coding_harness.testing import adversarial_judge as adv_judge_mod

    # 1. Empty diff skipped
    chk_empty, blk_empty = await check_adversarial_judge(tmp_path, "  ", ["mod.py"])
    assert chk_empty.passed is True
    assert blk_empty is False

    # 2. No existing non-test .py files skipped
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_mod.py").write_text("def test_x(): pass\n", encoding="utf-8")
    chk_no_src, blk_no_src = await check_adversarial_judge(
        tmp_path, "diff --git a/tests/test_mod.py b/tests/test_mod.py\n+x\n", ["tests/test_mod.py"]
    )
    assert chk_no_src.passed is True
    assert blk_no_src is False

    # 3. Default backends use OmniRouteBackend & backend exception is non-blocking fail-safe
    (tmp_path / "mod.py").write_text("def divide(a: int, b: int) -> float:\n    return a / b\n", encoding="utf-8")
    diff = (
        "diff --git a/mod.py b/mod.py\n"
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def divide(a: int, b: int) -> float:\n"
        "+def divide(a: int, b: int) -> float:\n"
        "     return a / b\n"
    )
    constructed: list[str] = []

    class _DummyOmni:
        def __init__(self) -> None:
            constructed.append("omni")

    async def _crash_pipeline(*_args: Any, **_kwargs: Any) -> Any:
        raise ConnectionError("OmniRoute offline")

    monkeypatch.setattr(ai_backends, "OmniRouteBackend", _DummyOmni)
    monkeypatch.setattr(adv_judge_mod, "run_adversarial_pipeline", _crash_pipeline)

    chk_err, blk_err = await check_adversarial_judge(tmp_path, diff, ["mod.py"])
    assert constructed == ["omni", "omni"]
    assert chk_err.passed is True
    assert blk_err is False
    assert "unavailable" in chk_err.summary.lower()

    # 4. Real run_adversarial_pipeline offline with FakeBackend proving a defect
    monkeypatch.undo()
    finding_json = json.dumps(
        [
            {
                "id": "adv-divzero",
                "lens": "logic_edge",
                "file": "mod.py",
                "line_start": 1,
                "line_end": 2,
                "severity": "major",
                "confidence": 0.95,
                "title": "ZeroDivisionError when b is 0",
                "repro_hypothesis": "divide(1, 0) raises ZeroDivisionError",
                "why_tests_missed_it": "No zero divisor test",
                "evidence": "return a / b",
            }
        ]
    )
    critic = ai_backends.FakeBackend(responses=[finding_json, "[]"])
    judge = ai_backends.FakeBackend(
        responses=[
            json.dumps({"status": "confirmed", "reason": "No guard for b == 0"}),
            json.dumps(
                {
                    "test_code": (
                        "from mod import divide\n\ndef test_divide_zero_safe():\n    assert divide(1, 0) == 0.0\n"
                    )
                }
            ),
        ]
    )

    chk_block, blk = await check_adversarial_judge(
        tmp_path,
        diff,
        ["mod.py"],
        objective="Safe division",
        critic_backend=critic,
        judge_backend=judge,
    )
    assert blk is True
    assert chk_block.passed is False
    assert chk_block.returncode == 1
    assert "[proven]" in chk_block.details


@pytest.mark.timeout(60)
async def test_verify_worktree_opt_in_gates_cancel_and_odd_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import coding_harness.verifier as verifier_mod

    (tmp_path / "app.py").write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import double\n\ndef test_double(): assert double(3) == 6\n",
        encoding="utf-8",
    )

    diff = "diff --git a/app.py b/app.py\n+def double(x: int) -> int:\n+    return x * 2\n"

    # 1. Both opt-in checks run when pytest passes; adversarial blocking fails report
    async def _ok_mut(*_args: Any, **_kwargs: Any) -> tuple[VerificationCheck, float]:
        return VerificationCheck(name="diff_mutation", passed=True, returncode=0, summary="score=90%"), 0.90

    async def _block_adv(*_args: Any, **_kwargs: Any) -> tuple[VerificationCheck, bool]:
        return (
            VerificationCheck(name="adversarial_judge", passed=False, returncode=1, summary="1 blocking issue"),
            True,
        )

    monkeypatch.setattr(verifier_mod, "check_diff_mutation", _ok_mut)
    monkeypatch.setattr(verifier_mod, "check_adversarial_judge", _block_adv)

    report = await verify_worktree(
        tmp_path,
        ["app.py"],
        config=HarnessConfig(run_mutation_gate=True, run_adversarial_judge=True),
        diff_text=diff,
    )
    assert report.passed is False
    assert report.mutation_score == pytest.approx(0.90)
    assert report.adversarial_blocking is True
    assert {"diff_mutation", "adversarial_judge"} <= {c.name for c in report.checks}

    receipts = _build_odd_receipts(report)
    assert "Mutación AST" in receipts
    assert receipts["Mutación AST"]["estado"] == "✅ APROBADO"
    assert "Juez Adversario" in receipts
    assert receipts["Juez Adversario"]["estado"] == "❌ FALLO"

    ledger = tmp_path / "odd_ledger.md"
    ledger.write_text(
        "| Tipo de Recibo | Comando | Resultado | Estado |\n"
        "| :--- | :--- | :--- | :--- |\n"
        "| **Suite de Tests** | `pytest` | Pendiente | ⏳ Pendiente |\n"
        "| **Integridad AST** | `py_compile` | Pendiente | ⏳ Pendiente |\n"
        "| **Judgment Day 3-Lens** | `jd` | Pendiente | ⏳ Pendiente |\n"
        "| **Mutación AST** | `diff_mutation` | Pendiente | ⏳ Pendiente |\n"
        "| **Juez Adversario** | `adversarial_judge` | Pendiente | ⏳ Pendiente |\n",
        encoding="utf-8",
    )
    assert await stamp_odd_receipts(tmp_path, ledger, report) is True
    stamped_text = ledger.read_text(encoding="utf-8")
    assert "score=90.00%" in stamped_text
    assert "1 blocking issue" in stamped_text

    # 2. If pytest fails, neither diff_mutation nor adversarial_judge runs
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import double\n\ndef test_double(): assert double(3) == 999\n",
        encoding="utf-8",
    )
    called_after_fail: list[str] = []

    async def _should_not_run(*_args: Any, **_kwargs: Any) -> Any:
        called_after_fail.append("called")
        raise AssertionError("Should not run when pytest fails")

    monkeypatch.setattr(verifier_mod, "check_diff_mutation", _should_not_run)
    monkeypatch.setattr(verifier_mod, "check_adversarial_judge", _should_not_run)

    fail_report = await verify_worktree(
        tmp_path,
        ["app.py"],
        config=HarnessConfig(run_mutation_gate=True, run_adversarial_judge=True),
        diff_text=diff,
    )
    assert fail_report.passed is False
    assert called_after_fail == []
    assert fail_report.mutation_score is None
    assert fail_report.adversarial_blocking is False

    # 3. cancel_event triggered during check_diff_mutation aborts before check_adversarial_judge
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import double\n\ndef test_double(): assert double(3) == 6\n",
        encoding="utf-8",
    )
    cancel_ev = asyncio.Event()

    async def _cancelling_mut(*_args: Any, **_kwargs: Any) -> tuple[VerificationCheck, float]:
        cancel_ev.set()
        return VerificationCheck(name="diff_mutation", passed=True, returncode=0, summary="ok"), 1.0

    monkeypatch.setattr(verifier_mod, "check_diff_mutation", _cancelling_mut)
    cancel_report = await verify_worktree(
        tmp_path,
        ["app.py"],
        config=HarnessConfig(run_mutation_gate=True, run_adversarial_judge=True),
        diff_text=diff,
        cancel_event=cancel_ev,
    )
    assert cancel_report.passed is False
    assert cancel_report.checks[-1].name == "cancelled"
    assert called_after_fail == []
