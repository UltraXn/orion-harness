"""Unit tests for ASDD Stage 0-5d: Pipeline Orchestrator, Rollback and 2-Plane Loop (Slice 8)."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from coding_harness.asdd.models import Decision, PipelineRun, SliceSpec, SpecDoc
from coding_harness.asdd.pipeline import (
    ASDDPipeline,
    _get_slice_diff,
    _read_slice_file_contents,
    rollback_to_head,
    slugify,
)
from coding_harness.contracts import JobStatus, MutantResult, MutationReport
from coding_harness.store import HarnessStore
from coding_harness.testing.contracts import AdversarialFinding, JudgeVerdict


def _init_git_repo(repo_path: Path) -> str:
    """Helper to initialize git repo synchronously."""
    subprocess.run(["git", "init"], cwd=repo_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_path, check=True, capture_output=True)

    dummy_init = repo_path / "README.md"
    dummy_init.write_text("# Repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_path, check=True, capture_output=True)

    c_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_path, check=True, capture_output=True, text=True)
    return c_proc.stdout.strip()


def test_slugify():
    """Test pure slugify helper."""
    assert slugify("Autonomous ASDD Pipeline!") == "autonomous-asdd-pipeline"
    assert slugify("Feature: Token Bucket (v2) Rate-Limiter") == "feature-token-bucket-v2-rate-limiter"
    assert slugify("   ---abc___def---   ") == "abc-def"


def test_read_slice_file_contents_filters_outside_and_missing(tmp_path: Path):
    """Verify _read_slice_file_contents skips traversal/missing paths and reads real files."""
    outside = tmp_path / "escape.py"
    outside.write_text("secret = 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    real_file = repo / "real.py"
    real_file.write_text("ok = True\n", encoding="utf-8")

    contents = _read_slice_file_contents(repo, ["", "../escape.py", "missing.py", "real.py"])
    assert contents == {"real.py": "ok = True\n"}


def test_get_slice_diff_handles_zero_empty_and_valid_base_sha(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    base_sha = _init_git_repo(repo)

    mod = repo / "app.py"
    mod.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add app"], cwd=repo, check=True, capture_output=True)

    mod.write_text("x = 2\n", encoding="utf-8")

    head_diff = _get_slice_diff(repo, "HEAD")
    assert "+x = 2" in head_diff
    assert "+x = 1" not in head_diff
    assert _get_slice_diff(repo, "0" * 40) == head_diff
    assert _get_slice_diff(repo, "") == head_diff

    base_diff = _get_slice_diff(repo, base_sha)
    assert "+x = 2" in base_diff
    assert "a/app.py" in base_diff
    assert _get_slice_diff(tmp_path / "missing_repo", base_sha) == ""


@pytest.mark.asyncio
async def test_rollback_to_head(tmp_path: Path):
    """Test rollback_to_head cleanly restores tracked files and cleans untracked files."""
    repo = tmp_path / "repo"
    repo.mkdir()

    initial_sha = await asyncio.to_thread(_init_git_repo, repo)

    tracked_file = repo / "tracked.py"
    tracked_file.write_text("initial = True\n", encoding="utf-8")

    def _commit_tracked() -> str:
        subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "add tracked"], cwd=repo, check=True, capture_output=True)
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
        return rev.stdout.strip()

    initial_sha = await asyncio.to_thread(_commit_tracked)

    # Simulate dirty worktree from failed slice
    tracked_file.write_text("corrupted = True\n", encoding="utf-8")
    untracked_file = repo / "untracked_new.py"
    untracked_file.write_text("garbage = True\n", encoding="utf-8")

    assert tracked_file.read_text(encoding="utf-8") == "corrupted = True\n"
    assert untracked_file.exists()

    # Execute rollback
    await rollback_to_head(repo, initial_sha)

    # Verify rollback outcome
    assert tracked_file.read_text(encoding="utf-8") == "initial = True\n"
    assert not untracked_file.exists()


@pytest.mark.asyncio
async def test_pipeline_execution_success(tmp_path: Path):
    """Test full pipeline lifecycle advancing through stages 0 to 5d successfully."""
    store = HarnessStore(db_path=tmp_path / "harness.db")

    repo = tmp_path / "worktree_repo"
    repo.mkdir()
    await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(
        repo_path=str(repo),
        store=store,
    )

    mock_decisions = [
        Decision(
            decision_id="d1",
            run_id="run-1",
            question="Which database?",
            options=["SQLite", "Postgres"],
            selected_option="SQLite",
            rationale="Embedded",
            arbiter_status="ACCEPTED",
            needs_review=False,
        )
    ]

    mock_slice = SliceSpec(
        index=0,
        title="Slice Zero",
        goal="Add basic module",
        files_to_create=["module_zero.py"],
        files_to_modify=[],
        test_file="tests/test_module_zero.py",
        estimated_loc=50,
    )

    mock_spec = SpecDoc(
        title="Test Feature Pipeline",
        goals=["Goal"],
        non_goals=[],
        glossary={},
        contracts=["Contract A"],
        gherkin_scenarios=[],
        observability_signals=[],
        slices=[mock_slice],
        raw_markdown="# Spec\n",
    )

    mock_mutation = MutationReport(
        total_mutants=10,
        killed_mutants=8,
        survived_mutants=2,
        timeout_mutants=0,
        score=0.8,
        results=[],
    )

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock) as mock_elicit,
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock) as mock_gen_spec,
        patch("coding_harness.asdd.pipeline.save_spec_and_create_ledger", new_callable=AsyncMock) as mock_save_spec,
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock) as mock_goldfish,
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals") as mock_evals,
        patch("coding_harness.asdd.pipeline.generate_slice_tests", new_callable=AsyncMock) as mock_slice_tests,
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock) as mock_red,
        patch("coding_harness.asdd.pipeline.run_mutation_analysis", new_callable=AsyncMock) as mock_mut_runner,
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", new_callable=AsyncMock) as mock_runner_task,
    ):
        mock_elicit.return_value = mock_decisions
        mock_gen_spec.return_value = mock_spec
        mock_save_spec.return_value = (repo / "docs" / "specs" / "spec.md", repo / ".superpowers" / "odd" / "spec.md")
        mock_goldfish.return_value = []
        mock_evals.return_value = repo / "tests" / "evals" / "eval_test.py"
        mock_slice_tests.return_value = repo / "tests" / "test_module_zero.py"
        mock_red.return_value = (True, "Genuine RED failure")
        mock_mut_runner.return_value = mock_mutation

        # Mock runner returning SUCCESS
        mock_result = AsyncMock()
        mock_result.status = JobStatus.COMPLETED
        mock_result.changed_files = ["module_zero.py"]
        mock_runner_task.return_value = mock_result

        run = await pipeline.run(
            idea="Build rate limiter service",
            tier=2,
        )

    assert isinstance(run, PipelineRun)
    assert run.status == "COMPLETED"
    assert run.last_committed_slice == 0
    assert run.current_stage == "STAGE_5_SLICES"


def _build_single_slice_fixtures(repo: Path) -> tuple[list[Decision], SliceSpec, SpecDoc]:
    decisions = [
        Decision(
            decision_id="d1",
            run_id="run-1",
            question="Which database?",
            options=["SQLite", "Postgres"],
            selected_option="SQLite",
            rationale="Embedded",
            arbiter_status="ACCEPTED",
            needs_review=False,
        )
    ]
    slice_spec = SliceSpec(
        index=0,
        title="Slice Zero",
        goal="Add basic module",
        files_to_create=["module_zero.py"],
        files_to_modify=[],
        test_file="tests/test_module_zero.py",
        estimated_loc=50,
    )
    spec = SpecDoc(
        title="Test Feature Pipeline",
        goals=["Goal"],
        non_goals=[],
        glossary={},
        contracts=["Contract A"],
        gherkin_scenarios=[],
        observability_signals=[],
        slices=[slice_spec],
        raw_markdown="# Spec\n",
    )
    return decisions, slice_spec, spec


def _git_head(repo: Path) -> str:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    return proc.stdout.strip()


@pytest.mark.asyncio
async def test_pipeline_mutation_gate_strengthens_and_recovers(tmp_path: Path):
    """Mutation < 0.80 triggers 1 strengthen retry; 2nd pass >= 0.80 completes with updated hash and Decision."""
    store = HarnessStore(db_path=tmp_path / "harness.db")
    repo = tmp_path / "worktree repo"
    repo.mkdir()
    await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(repo_path=str(repo), store=store)
    mock_decisions, mock_slice, mock_spec = _build_single_slice_fixtures(repo)

    test_file_path = repo / mock_slice.test_file
    initial_test_code = "def test_initial():\n    assert True\n"
    strengthened_test_code = "def test_initial():\n    assert True\n\ndef test_killed():\n    assert 1 + 1 == 2\n"
    initial_sha256 = hashlib.sha256(initial_test_code.encode("utf-8")).hexdigest()
    strengthened_sha256 = hashlib.sha256(strengthened_test_code.encode("utf-8")).hexdigest()

    async def _create_initial_test(*args, **kwargs) -> Path:
        test_file_path.parent.mkdir(parents=True, exist_ok=True)
        test_file_path.write_text(initial_test_code, encoding="utf-8", newline="\n")
        return test_file_path

    strengthen_decision = Decision(
        decision_id="dec-strengthen-001",
        run_id="will-be-matched",
        question="Strengthen tests against 2 surviving mutants",
        options=["Strengthen tests", "Keep existing tests"],
        selected_option="Strengthen tests",
        rationale="Added boundary test to kill surviving mutants",
        arbiter_status="ACCEPTED",
        needs_review=False,
    )

    async def _strengthen_side_effect(worktree, slice_spec, survivors, *, run_id: str):
        assert len(survivors) == 2
        assert all(s.status == "survived" for s in survivors)
        (Path(worktree) / slice_spec.test_file).write_text(strengthened_test_code, encoding="utf-8", newline="\n")
        strengthen_decision.run_id = run_id
        return True, strengthen_decision

    mutants = [
        MutantResult(mutant_id="m1", file_path="module_zero.py", line_no=1, operator="AddSub", status="survived"),
        MutantResult(mutant_id="m2", file_path="module_zero.py", line_no=2, operator="EqNotEq", status="survived"),
        MutantResult(mutant_id="m3", file_path="module_zero.py", line_no=3, operator="ReturnNone", status="killed"),
    ]
    report_low = MutationReport(
        total_mutants=10,
        killed_mutants=6,
        survived_mutants=4,
        timeout_mutants=0,
        score=0.60,
        results=mutants,
        gate_enforced=True,
        passed=False,
        threshold=0.80,
    )
    report_high = MutationReport(
        total_mutants=10,
        killed_mutants=9,
        survived_mutants=1,
        timeout_mutants=0,
        score=0.90,
        results=[],
        gate_enforced=True,
        passed=True,
        threshold=0.80,
    )

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock, return_value=mock_decisions),
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock, return_value=mock_spec),
        patch(
            "coding_harness.asdd.pipeline.save_spec_and_create_ledger",
            new_callable=AsyncMock,
            return_value=(repo / "spec.md", repo / "odd.md"),
        ),
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock, return_value=[]),
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals", return_value=repo / "tests" / "eval.py"),
        patch("coding_harness.asdd.pipeline.generate_slice_tests", side_effect=_create_initial_test),
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock, return_value=(True, "RED")),
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", new_callable=AsyncMock) as mock_runner_task,
        patch("coding_harness.asdd.pipeline.run_mutation_analysis", new_callable=AsyncMock) as mock_mut_runner,
        patch(
            "coding_harness.asdd.pipeline.strengthen_tests_for_survivors",
            side_effect=_strengthen_side_effect,
        ) as mock_strengthen,
    ):
        mock_result = AsyncMock()
        mock_result.status = JobStatus.COMPLETED
        mock_result.changed_files = ["module_zero.py"]
        mock_runner_task.return_value = mock_result
        mock_mut_runner.side_effect = [report_low, report_high]

        run = await pipeline.run(idea="Build rate limiter", tier=2)

    assert run.status == "COMPLETED"
    assert run.last_committed_slice == 0
    assert mock_mut_runner.await_count == 2
    assert mock_strengthen.call_count == 1
    assert run.locked_test_hashes["tests/test_module_zero.py"] == strengthened_sha256
    assert run.locked_test_hashes["tests/test_module_zero.py"] != initial_sha256

    saved_decisions = store.get_decisions_for_run(run.run_id)
    assert any(d.decision_id == "dec-strengthen-001" for d in saved_decisions)


@pytest.mark.asyncio
async def test_pipeline_mutation_gate_fails_after_retry_and_rolls_back(tmp_path: Path):
    """Mutation < 0.80 after 1 strengthen retry rolls back worktree, marks FAILED, and makes no commit."""
    store = HarnessStore(db_path=tmp_path / "harness.db")
    repo = tmp_path / "worktree_repo"
    repo.mkdir()
    initial_sha = await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(repo_path=str(repo), store=store)
    mock_decisions, mock_slice, mock_spec = _build_single_slice_fixtures(repo)
    test_file_path = repo / mock_slice.test_file

    async def _create_initial_test(*args, **kwargs) -> Path:
        test_file_path.parent.mkdir(parents=True, exist_ok=True)
        test_file_path.write_text("def test_initial():\n    assert True\n", encoding="utf-8")
        return test_file_path

    async def _implement_slice(*args, **kwargs):
        (repo / "module_zero.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        res = AsyncMock()
        res.status = JobStatus.COMPLETED
        res.changed_files = ["module_zero.py"]
        return res

    async def _strengthen_still_weak(worktree, slice_spec, survivors, *, run_id: str):
        (Path(worktree) / slice_spec.test_file).write_text(
            "def test_initial():\n    assert True\n\ndef test_weak():\n    assert True\n",
            encoding="utf-8",
        )
        return True, Decision(
            decision_id="dec-weak",
            run_id=run_id,
            question="Strengthen",
            options=["Strengthen"],
            selected_option="Strengthen",
            rationale="Retry attempt",
            arbiter_status="ACCEPTED",
            needs_review=False,
        )

    # Mock MutationReport WITHOUT gate_enforced/passed kwargs to verify backwards-compatible inspection
    report_low_1 = MutationReport(
        total_mutants=10,
        killed_mutants=5,
        survived_mutants=5,
        timeout_mutants=0,
        score=0.50,
        results=[
            MutantResult(mutant_id="m1", file_path="module_zero.py", line_no=1, operator="AddSub", status="survived")
        ],
    )
    report_low_2 = MutationReport(
        total_mutants=10,
        killed_mutants=7,
        survived_mutants=3,
        timeout_mutants=0,
        score=0.70,
        results=[],
    )

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock, return_value=mock_decisions),
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock, return_value=mock_spec),
        patch(
            "coding_harness.asdd.pipeline.save_spec_and_create_ledger",
            new_callable=AsyncMock,
            return_value=(repo / "spec.md", repo / "odd.md"),
        ),
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock, return_value=[]),
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals", return_value=repo / "tests" / "eval.py"),
        patch("coding_harness.asdd.pipeline.generate_slice_tests", side_effect=_create_initial_test),
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock, return_value=(True, "RED")),
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", side_effect=_implement_slice),
        patch("coding_harness.asdd.pipeline.run_mutation_analysis", new_callable=AsyncMock) as mock_mut_runner,
        patch(
            "coding_harness.asdd.pipeline.strengthen_tests_for_survivors",
            side_effect=_strengthen_still_weak,
        ) as mock_strengthen,
    ):
        mock_mut_runner.side_effect = [report_low_1, report_low_2]
        run = await pipeline.run(idea="Build rate limiter", tier=2)

    assert run.status == "FAILED"
    assert run.last_committed_slice == -1
    assert run.error_message is not None and "failed mutation gate" in run.error_message
    assert mock_mut_runner.await_count == 2
    assert mock_strengthen.call_count == 1
    assert await asyncio.to_thread(_git_head, repo) == initial_sha
    assert not (repo / "module_zero.py").exists()
    persisted = store.get_pipeline_run(run.run_id)
    assert persisted is not None and persisted.status == "FAILED"


@pytest.mark.asyncio
async def test_pipeline_stage_5c_passes_argv_list_test_commands(tmp_path: Path):
    """Stage 5c passes list-of-argv test_commands to run_mutation_analysis, never a shell string."""
    store = HarnessStore(db_path=tmp_path / "harness.db")
    repo = tmp_path / "worktree with spaces"
    repo.mkdir()
    await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(repo_path=str(repo), store=store)
    mock_decisions, mock_slice, mock_spec = _build_single_slice_fixtures(repo)
    mock_slice.test_file = "tests/test module zero.py"

    mock_mutation = MutationReport(
        total_mutants=6,
        killed_mutants=6,
        survived_mutants=0,
        timeout_mutants=0,
        score=1.0,
        results=[],
    )

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock, return_value=mock_decisions),
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock, return_value=mock_spec),
        patch(
            "coding_harness.asdd.pipeline.save_spec_and_create_ledger",
            new_callable=AsyncMock,
            return_value=(repo / "spec.md", repo / "odd.md"),
        ),
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock, return_value=[]),
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals", return_value=repo / "tests" / "eval.py"),
        patch(
            "coding_harness.asdd.pipeline.generate_slice_tests",
            new_callable=AsyncMock,
            return_value=repo / mock_slice.test_file,
        ),
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock, return_value=(True, "RED")),
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", new_callable=AsyncMock) as mock_runner_task,
        patch(
            "coding_harness.asdd.pipeline.run_mutation_analysis",
            new_callable=AsyncMock,
            return_value=mock_mutation,
        ) as mock_mut_runner,
    ):
        mock_result = AsyncMock()
        mock_result.status = JobStatus.COMPLETED
        mock_result.changed_files = ["module_zero.py"]
        mock_runner_task.return_value = mock_result

        run = await pipeline.run(idea="Space path check", tier=2)

    assert run.status == "COMPLETED"
    mut_kwargs = mock_mut_runner.await_args.kwargs
    cmds = mut_kwargs["test_commands"]
    assert isinstance(cmds, list)
    assert len(cmds) == 1
    assert isinstance(cmds[0], list)
    assert cmds[0] == [sys.executable, "-m", "pytest", "tests/test module zero.py", "-q"]
    assert mut_kwargs["threshold"] == 0.80
    assert mut_kwargs["min_mutants_for_gate"] == 5


@pytest.mark.asyncio
async def test_pipeline_adversarial_judge_proven_blocker_rolls_back(tmp_path: Path):
    """enable_adversarial_judge=True with a proven blocker rolls back worktree and marks FAILED."""
    store = HarnessStore(db_path=tmp_path / "harness.db")
    repo = tmp_path / "worktree_repo"
    repo.mkdir()
    initial_sha = await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(repo_path=str(repo), store=store)
    mock_decisions, mock_slice, mock_spec = _build_single_slice_fixtures(repo)

    async def _implement_slice(*args, **kwargs):
        (repo / "module_zero.py").write_text("def divide(a, b):\n    return a / b\n", encoding="utf-8")
        res = AsyncMock()
        res.status = JobStatus.COMPLETED
        res.changed_files = ["module_zero.py"]
        return res

    finding = AdversarialFinding(
        id="adv-001",
        lens="logic_edge",
        file="module_zero.py",
        line_start=1,
        line_end=2,
        severity="critical",
        confidence=0.95,
        title="ZeroDivisionError on b=0",
        repro_hypothesis="divide(1, 0) raises ZeroDivisionError",
        why_tests_missed_it="Only tested b=2",
    )
    proven_verdict = JudgeVerdict(finding=finding, status="proven", skeptical_reason="Reproduced")
    blocker_msg = "[adv-001] proven (critical) module_zero.py:1 - ZeroDivisionError on b=0"

    fake_critic = object()
    fake_judge = object()

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock, return_value=mock_decisions),
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock, return_value=mock_spec),
        patch(
            "coding_harness.asdd.pipeline.save_spec_and_create_ledger",
            new_callable=AsyncMock,
            return_value=(repo / "spec.md", repo / "odd.md"),
        ),
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock, return_value=[]),
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals", return_value=repo / "tests" / "eval.py"),
        patch(
            "coding_harness.asdd.pipeline.generate_slice_tests",
            new_callable=AsyncMock,
            return_value=repo / mock_slice.test_file,
        ),
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock, return_value=(True, "RED")),
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", side_effect=_implement_slice),
        patch(
            "coding_harness.asdd.pipeline.run_mutation_analysis",
            new_callable=AsyncMock,
            return_value=MutationReport(
                total_mutants=6, killed_mutants=6, survived_mutants=0, timeout_mutants=0, score=1.0
            ),
        ),
        patch(
            "coding_harness.asdd.pipeline.run_adversarial_pipeline",
            new_callable=AsyncMock,
            return_value=([proven_verdict], [blocker_msg]),
        ) as mock_adv,
    ):
        run = await pipeline.run(
            idea="Build divider",
            tier=2,
            enable_adversarial_judge=True,
            strict_static_judge=True,
            critic_backend=fake_critic,
            judge_backend=fake_judge,
        )

    assert run.status == "FAILED"
    assert run.last_committed_slice == -1
    assert run.error_message is not None and "blocked by adversarial judge" in run.error_message
    assert await asyncio.to_thread(_git_head, repo) == initial_sha
    assert not (repo / "module_zero.py").exists()

    adv_kwargs = mock_adv.await_args.kwargs
    assert adv_kwargs["critic_backend"] is fake_critic
    assert adv_kwargs["judge_backend"] is fake_judge
    assert adv_kwargs["strict_static"] is True
    assert "module_zero.py" in adv_kwargs["file_contents"]


@pytest.mark.asyncio
async def test_pipeline_adversarial_judge_clean_or_refuted_completes(tmp_path: Path):
    """enable_adversarial_judge=True with refuted/unverified/empty blockers completes and commits slice."""
    store = HarnessStore(db_path=tmp_path / "harness.db")
    repo = tmp_path / "worktree_repo"
    repo.mkdir()
    initial_sha = await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(repo_path=str(repo), store=store)
    mock_decisions, mock_slice, mock_spec = _build_single_slice_fixtures(repo)

    async def _implement_slice(*args, **kwargs):
        (repo / "module_zero.py").write_text("def divide(a, b):\n    return a / b if b else 0\n", encoding="utf-8")
        res = AsyncMock()
        res.status = JobStatus.COMPLETED
        res.changed_files = ["module_zero.py"]
        return res

    finding = AdversarialFinding(
        id="adv-002",
        lens="logic_edge",
        file="module_zero.py",
        line_start=1,
        line_end=2,
        severity="major",
        confidence=0.70,
        title="Possible zero division",
        repro_hypothesis="divide(1, 0)",
        why_tests_missed_it="n/a",
    )
    non_blocking_verdicts = [
        JudgeVerdict(finding=finding, status="refuted", skeptical_reason="Guarded by if b"),
        JudgeVerdict(finding=finding, status="unverified", skeptical_reason="Backend timeout"),
    ]

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock, return_value=mock_decisions),
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock, return_value=mock_spec),
        patch(
            "coding_harness.asdd.pipeline.save_spec_and_create_ledger",
            new_callable=AsyncMock,
            return_value=(repo / "spec.md", repo / "odd.md"),
        ),
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock, return_value=[]),
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals", return_value=repo / "tests" / "eval.py"),
        patch(
            "coding_harness.asdd.pipeline.generate_slice_tests",
            new_callable=AsyncMock,
            return_value=repo / mock_slice.test_file,
        ),
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock, return_value=(True, "RED")),
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", side_effect=_implement_slice),
        patch(
            "coding_harness.asdd.pipeline.run_mutation_analysis",
            new_callable=AsyncMock,
            return_value=MutationReport(
                total_mutants=6, killed_mutants=6, survived_mutants=0, timeout_mutants=0, score=1.0
            ),
        ),
        patch(
            "coding_harness.asdd.pipeline.run_adversarial_pipeline",
            new_callable=AsyncMock,
            return_value=(non_blocking_verdicts, []),
        ),
    ):
        run = await pipeline.run(
            idea="Build safe divider",
            tier=2,
            enable_adversarial_judge=True,
        )

    assert run.status == "COMPLETED"
    assert run.last_committed_slice == 0
    assert await asyncio.to_thread(_git_head, repo) != initial_sha


@pytest.mark.asyncio
async def test_pipeline_adversarial_judge_backend_error_is_failsafe(tmp_path: Path):
    """enable_adversarial_judge=True continues fail-safe if adversarial pipeline throws an exception."""
    store = HarnessStore(db_path=tmp_path / "harness.db")
    repo = tmp_path / "worktree_repo"
    repo.mkdir()
    await asyncio.to_thread(_init_git_repo, repo)

    pipeline = ASDDPipeline(repo_path=str(repo), store=store)
    mock_decisions, mock_slice, mock_spec = _build_single_slice_fixtures(repo)

    with (
        patch("coding_harness.asdd.pipeline.elicit_and_arbitrate", new_callable=AsyncMock, return_value=mock_decisions),
        patch("coding_harness.asdd.pipeline.scan_codebase_symbols", return_value={}),
        patch("coding_harness.asdd.pipeline.generate_spec_doc", new_callable=AsyncMock, return_value=mock_spec),
        patch(
            "coding_harness.asdd.pipeline.save_spec_and_create_ledger",
            new_callable=AsyncMock,
            return_value=(repo / "spec.md", repo / "odd.md"),
        ),
        patch("coding_harness.asdd.pipeline.run_goldfish_review", new_callable=AsyncMock, return_value=[]),
        patch("coding_harness.asdd.pipeline.generate_acceptance_evals", return_value=repo / "tests" / "eval.py"),
        patch(
            "coding_harness.asdd.pipeline.generate_slice_tests",
            new_callable=AsyncMock,
            return_value=repo / mock_slice.test_file,
        ),
        patch("coding_harness.asdd.pipeline.verify_red_status", new_callable=AsyncMock, return_value=(True, "RED")),
        patch("coding_harness.asdd.pipeline.CodingHarnessRunner.run", new_callable=AsyncMock) as mock_runner_task,
        patch(
            "coding_harness.asdd.pipeline.run_mutation_analysis",
            new_callable=AsyncMock,
            return_value=MutationReport(
                total_mutants=6, killed_mutants=6, survived_mutants=0, timeout_mutants=0, score=1.0
            ),
        ),
        patch(
            "coding_harness.asdd.pipeline.run_adversarial_pipeline",
            new_callable=AsyncMock,
            side_effect=RuntimeError("OmniRoute unreachable"),
        ),
    ):
        mock_result = AsyncMock()
        mock_result.status = JobStatus.COMPLETED
        mock_result.changed_files = ["module_zero.py"]
        mock_runner_task.return_value = mock_result

        run = await pipeline.run(
            idea="Build resilient service",
            tier=2,
            enable_adversarial_judge=True,
        )

    assert run.status == "COMPLETED"
    assert run.last_committed_slice == 0
