import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from coding_harness.contracts import MutationReport
from coding_harness.mutation import (
    _extract_pytest_targets,
    _is_test_source_path,
    _resolve_python_executable,
    _strip_outer_quotes,
    generate_mutants_for_source,
    run_mutation_analysis,
)


def test_ast_mutator_operators():
    source = """
def calc(a, b):
    flag = True
    if a == b and a < 10:
        return a + b
    return 0
"""
    mutants = generate_mutants_for_source(source, "calc.py")
    assert len(mutants) >= 5

    operators_found = {m["operator"] for m in mutants}
    # Check that key operators were generated
    assert "AddSub" in operators_found
    assert "EqNotEq" in operators_found
    assert "TrueFalse" in operators_found
    assert "AndOr" in operators_found
    assert "ReturnNone" in operators_found or "NumInc" in operators_found


def test_mutation_helpers_resolve_python_and_extract_targets(tmp_path: Path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _resolve_python_executable(plain) == sys.executable

    repo = tmp_path / "repo"
    wt = repo / ".worktrees" / "slice-1"
    wt.mkdir(parents=True)
    parent_win_py = repo / ".venv" / "Scripts" / "python.exe"
    parent_win_py.parent.mkdir(parents=True)
    parent_win_py.write_text("", encoding="utf-8")
    parent_posix_py = repo / ".venv" / "bin" / "python"
    parent_posix_py.parent.mkdir(parents=True)
    parent_posix_py.write_text("", encoding="utf-8")
    assert Path(_resolve_python_executable(wt)) == (parent_win_py if os.name == "nt" else parent_posix_py)

    wt_win_py = wt / ".venv" / "Scripts" / "python.exe"
    wt_win_py.parent.mkdir(parents=True)
    wt_win_py.write_text("", encoding="utf-8")
    wt_posix_py = wt / ".venv" / "bin" / "python"
    wt_posix_py.parent.mkdir(parents=True)
    wt_posix_py.write_text("", encoding="utf-8")
    assert Path(_resolve_python_executable(wt)) == (wt_win_py if os.name == "nt" else wt_posix_py)

    assert _strip_outer_quotes('"hello world"') == "hello world"
    assert _strip_outer_quotes("'abc'") == "abc"
    assert _strip_outer_quotes('""') == ""
    assert _strip_outer_quotes("plain") == "plain"

    assert _is_test_source_path(Path("tests/test_x.py")) is True
    assert _is_test_source_path(Path("pkg/tests/helper.py")) is True
    assert _is_test_source_path(Path("test_root.py")) is True
    assert _is_test_source_path(Path("pkg/conftest.py")) is True
    assert _is_test_source_path(Path("pkg/foo_test.py")) is True
    assert _is_test_source_path(Path("coding_harness/asdd/test_author.py")) is False

    targets = _extract_pytest_targets(
        wt,
        [
            f'"{wt_win_py}" -m pytest -k smoke -- "tests/test a.py" -q',
            [str(wt_win_py), "-m", "pytest", "tests/test_b.py::test_fn"],
        ],
    )
    assert targets == ["tests/test a.py", "tests/test_b.py::test_fn"]


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_strong_tests(tmp_path: Path):
    # Setup a mini-repo with source and strong tests
    src_file = tmp_path / "math_ops.py"
    src_file.write_text(
        "def add(a, b):\n    if a == 0:\n        return b\n    return a + b\n",
        encoding="utf-8",
    )

    test_file = tmp_path / "test_math_ops.py"
    test_file.write_text(
        "from math_ops import add\n"
        "def test_add():\n"
        "    assert add(0, 5) == 5\n"
        "    assert add(2, 3) == 5\n"
        "    assert add(10, 20) == 30\n",
        encoding="utf-8",
    )

    py_exe = sys.executable
    test_cmd = [py_exe, "-m", "pytest", "test_math_ops.py", "-q"]

    report: MutationReport = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["math_ops.py"],
        test_commands=[test_cmd],
        max_mutants=4,
        timeout_per_mutant=10.0,
        max_workers=6,
    )

    assert isinstance(report, MutationReport)
    assert report.total_mutants > 0
    # Strong tests should kill all or almost all mutants
    assert report.score >= 0.6
    assert report.killed_mutants + report.timeout_mutants >= report.survived_mutants


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_weak_tests(tmp_path: Path):
    src_file = tmp_path / "algo.py"
    src_file.write_text(
        "def compute(x):\n    return x + 10\n",
        encoding="utf-8",
    )

    test_file = tmp_path / "test_algo.py"
    test_file.write_text(
        "from algo import compute\n"
        "def test_compute():\n"
        "    # Weak assertion that doesn't check the output value\n"
        "    res = compute(5)\n"
        "    assert res is not None\n",
        encoding="utf-8",
    )

    py_exe = sys.executable
    test_cmd = [py_exe, "-m", "pytest", "test_algo.py", "-q"]

    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["algo.py"],
        test_commands=[test_cmd],
        max_mutants=4,
        timeout_per_mutant=10.0,
        max_workers=6,
    )

    # In a weak test, mutating '+' to '-' still returns a non-None number, so mutant survives!
    assert report.total_mutants > 0
    assert report.survived_mutants > 0
    assert report.score < 1.0


@pytest.mark.asyncio
async def test_run_mutation_analysis_no_mutants(tmp_path: Path):
    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=[],
        test_commands=[],
    )
    assert report.total_mutants == 0
    assert report.score == 1.0
    assert report.results == []
    assert report.gate_enforced is False
    assert report.passed is True
    assert report.threshold == 0.80


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_zero_copy_leaves_disk_sha256_untouched(tmp_path: Path):
    src_file = tmp_path / "ledger.py"
    src_file.write_text(
        "def balance_ok(balance, cost):\n    return balance >= cost\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_ledger.py"
    test_file.write_text(
        "from ledger import balance_ok\n"
        "def test_balance_ok():\n"
        "    assert balance_ok(10, 10) is True\n"
        "    assert balance_ok(9, 10) is False\n",
        encoding="utf-8",
    )
    before_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()

    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["ledger.py"],
        test_commands=[[sys.executable, "-m", "pytest", "test_ledger.py", "-q"]],
        max_mutants=2,
        max_workers=6,
    )

    after_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()
    assert after_sha == before_sha
    assert report.total_mutants > 0
    assert report.killed_mutants > 0


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_windows_spaces_in_string_command(tmp_path: Path):
    src_file = tmp_path / "space_ops.py"
    src_file.write_text(
        "def mul_add(a, b):\n    return a + b\n",
        encoding="utf-8",
    )
    spaced_dir = tmp_path / "Abyssal Throughts tests"
    spaced_dir.mkdir()
    test_file = spaced_dir / "test_space_ops.py"
    test_file.write_text(
        "from space_ops import mul_add\ndef test_mul_add():\n    assert mul_add(2, 3) == 5\n",
        encoding="utf-8",
    )

    cmd_str = f'"{sys.executable}" -m pytest -- "{test_file}" -q'
    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["space_ops.py"],
        test_commands=[cmd_str],
        max_mutants=2,
        max_workers=6,
    )

    assert report.total_mutants > 0
    assert report.killed_mutants == report.total_mutants


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_boundary_operators_and_not_remove(tmp_path: Path):
    src_file = tmp_path / "bounds.py"
    src_file.write_text(
        "def check_limits(x, limit, invert):\n"
        "    if x > limit:\n"
        "        return False\n"
        "    if x <= 0:\n"
        "        return False\n"
        "    return not invert\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_bounds.py"
    test_file.write_text(
        "from bounds import check_limits\n"
        "def test_check_limits():\n"
        "    assert check_limits(5, 5, False) is True\n"
        "    assert check_limits(6, 5, False) is False\n"
        "    assert check_limits(0, 5, False) is False\n"
        "    assert check_limits(1, 5, True) is False\n",
        encoding="utf-8",
    )

    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["bounds.py"],
        test_commands=[[sys.executable, "-m", "pytest", "test_bounds.py", "-q"]],
        max_mutants=3,
        max_workers=6,
    )

    by_op = {r.operator: r for r in report.results}
    for op in ("Gt->GtE", "LtE->Lt", "NotRemove"):
        assert op in by_op
        assert by_op[op].status == "killed"


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_gate_enforced_below_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_file = tmp_path / "weak_gate.py"
    src_file.write_text(
        "def pipeline(a, b):\n    if a > 0 and b <= 10:\n        return (a + b) - 1\n    return 0\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_weak_gate.py"
    test_file.write_text(
        "from weak_gate import pipeline\ndef test_pipeline_smoke():\n    assert pipeline(2, 3) is not None\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("coding_harness.testing.diff_mutation._run_pytest_subprocess", AsyncMock(return_value=(0, "")))

    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["weak_gate.py"],
        test_commands=[[sys.executable, "-m", "pytest", "test_weak_gate.py", "-q"]],
        max_mutants=5,
        max_workers=6,
        threshold=0.80,
        min_mutants_for_gate=5,
    )

    assert report.total_mutants >= 5
    assert report.gate_enforced is True
    assert report.threshold == 0.80
    assert report.score < 0.80
    assert report.passed is False


@pytest.mark.timeout(60)
@pytest.mark.asyncio
async def test_run_mutation_analysis_diff_text_hunk_scoping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_file = tmp_path / "scoped.py"
    src_file.write_text(
        "def untouched(a):\n    return a + 1\n\n\ndef changed_fn(b):\n    return b + 2\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_scoped.py"
    test_file.write_text(
        "from scoped import changed_fn, untouched\n"
        "def test_scoped():\n"
        "    assert untouched(1) == 2\n"
        "    assert changed_fn(3) == 5\n",
        encoding="utf-8",
    )
    diff_text = (
        "diff --git a/scoped.py b/scoped.py\n"
        "--- a/scoped.py\n"
        "+++ b/scoped.py\n"
        "@@ -5,2 +5,2 @@\n"
        " def changed_fn(b):\n"
        "-    return b + 3\n"
        "+    return b + 2\n"
    )
    monkeypatch.setattr(
        "coding_harness.testing.diff_mutation._run_pytest_subprocess",
        AsyncMock(side_effect=[(0, ""), (1, "FAILED"), (1, "FAILED")]),
    )

    report = await run_mutation_analysis(
        worktree=tmp_path,
        changed_files=["scoped.py"],
        test_commands=[[sys.executable, "-m", "pytest", "test_scoped.py", "-q"]],
        max_mutants=2,
        max_workers=6,
        diff_text=diff_text,
    )

    assert report.total_mutants > 0
    assert all(r.line_no == 6 for r in report.results)
