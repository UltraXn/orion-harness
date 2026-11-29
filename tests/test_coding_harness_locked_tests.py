import hashlib
from pathlib import Path

import pytest

from coding_harness.contracts import HarnessConfig, HarnessTask, MutantResult, MutationReport
from coding_harness.fs_tools import create_file, edit_hashlines
from coding_harness.safety import (
    SHADOW_BLOCKED_FILENAMES,
    TEST_CONFIG_FILENAMES,
    SecurityViolationError,
    is_readonly_or_config_path,
    validate_writable_path,
)
from coding_harness.verifier import check_locked_tests, verify_worktree


def test_contracts_task_extensions_and_mutation_models():
    task = HarnessTask(
        goal="test task",
        repo_path=".",
        readonly_paths=["tests/test_foo.py", "conftest.py"],
        locked_file_hashes={"tests/test_foo.py": "abc123hash"},
    )
    assert task.readonly_paths == ["tests/test_foo.py", "conftest.py"]
    assert task.locked_file_hashes == {"tests/test_foo.py": "abc123hash"}

    # Mutation models
    m_res = MutantResult(
        mutant_id="m1",
        file_path="pkg/mod.py",
        line_no=10,
        operator="AddSub",
        status="killed",
    )
    assert m_res.status == "killed"

    report = MutationReport(
        total_mutants=10,
        killed_mutants=8,
        survived_mutants=2,
        timeout_mutants=0,
        score=0.8,
        results=[m_res],
    )
    assert report.score == 0.8
    assert len(report.results) == 1


def test_safety_blocked_filenames_and_readonly_paths(tmp_path: Path):
    for name in TEST_CONFIG_FILENAMES:
        assert is_readonly_or_config_path(name) is True
        with pytest.raises(SecurityViolationError):
            validate_writable_path(tmp_path, name)

    for name in SHADOW_BLOCKED_FILENAMES:
        assert is_readonly_or_config_path(name) is True
        with pytest.raises(SecurityViolationError):
            validate_writable_path(tmp_path, name)

    readonly_paths = ["tests/test_locked.py", "sub/locked_file.py"]
    assert is_readonly_or_config_path("tests/test_locked.py", readonly_paths=readonly_paths) is True
    assert is_readonly_or_config_path("tests/other.py", readonly_paths=readonly_paths) is False

    with pytest.raises(SecurityViolationError):
        validate_writable_path(tmp_path, "tests/test_locked.py", readonly_paths=readonly_paths)

    # Normal writable file should succeed
    writable = validate_writable_path(tmp_path, "src/my_code.py", readonly_paths=readonly_paths)
    assert writable.name == "my_code.py"


@pytest.mark.asyncio
async def test_fs_tools_enforce_readonly_paths(tmp_path: Path):
    locked_file = tmp_path / "tests" / "test_locked.py"
    locked_file.parent.mkdir(parents=True, exist_ok=True)
    locked_file.write_text("def test_ok(): pass\n", encoding="utf-8")

    readonly_paths = ["tests/test_locked.py"]

    # create_file with overwrite should raise SecurityViolationError
    with pytest.raises(SecurityViolationError):
        await create_file(
            tmp_path,
            "tests/test_locked.py",
            "modified content",
            overwrite=True,
            readonly_paths=readonly_paths,
        )

    # Creating a blocked test config should raise SecurityViolationError
    with pytest.raises(SecurityViolationError):
        await create_file(
            tmp_path,
            "conftest.py",
            "import pytest",
            overwrite=True,
            readonly_paths=readonly_paths,
        )

    # edit_hashlines on locked file should raise SecurityViolationError
    with pytest.raises(SecurityViolationError):
        await edit_hashlines(
            tmp_path,
            "tests/test_locked.py",
            [{"line_number": 1, "old_hash": "xxx", "new_content": "def test_mod(): pass"}],
            readonly_paths=readonly_paths,
        )


@pytest.mark.asyncio
async def test_verifier_check_locked_tests(tmp_path: Path):
    file1 = tmp_path / "tests" / "test_a.py"
    file1.parent.mkdir(parents=True, exist_ok=True)
    content1 = b"def test_1(): assert True\n"
    file1.write_bytes(content1)
    hash1 = hashlib.sha256(content1).hexdigest()

    locked_hashes = {"tests/test_a.py": hash1}

    # Pass case
    check_res = await check_locked_tests(tmp_path, locked_hashes)
    assert check_res.passed is True
    assert check_res.name == "locked_tests"

    # Corrupted content case
    file1.write_bytes(b"def test_1(): pass # modified\n")
    fail_res = await check_locked_tests(tmp_path, locked_hashes)
    assert fail_res.passed is False
    assert "corrupted" in fail_res.summary

    # Missing file case
    file1.unlink()
    missing_res = await check_locked_tests(tmp_path, locked_hashes)
    assert missing_res.passed is False


@pytest.mark.asyncio
async def test_verify_worktree_enforces_locked_tests(tmp_path: Path):
    file1 = tmp_path / "tests" / "test_a.py"
    file1.parent.mkdir(parents=True, exist_ok=True)
    file1.write_text("def test_a(): pass\n", encoding="utf-8")

    task = HarnessTask(
        goal="test",
        repo_path=str(tmp_path),
        locked_file_hashes={"tests/test_a.py": "invalid_expected_hash"},
        config=HarnessConfig(run_verifier=True),
    )

    report = await verify_worktree(
        tmp_path,
        changed_files=["tests/test_a.py"],
        task=task,
        config=task.config,
    )
    assert report.passed is False
    assert any(c.name == "locked_tests" and not c.passed for c in report.checks)
