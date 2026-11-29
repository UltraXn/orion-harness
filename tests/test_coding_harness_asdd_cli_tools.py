"""Unit tests for ASDD Slice 10: CLI Extension and Mesh Tools Adapter."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from coding_harness.asdd.models import PipelineRun
from coding_harness.cli import build_parser, main, run_cli
from coding_harness.contracts import BackendKind, HarnessRunResult, JobStatus
from coding_harness.tools_adapter import build_harness_task, tool_start_idea_pipeline


def test_cli_parser_mutual_exclusion():
    """Test --goal, --idea, and --resume are mutually exclusive."""
    parser = build_parser()

    # Specifying both --goal and --idea must fail
    with pytest.raises(SystemExit):
        parser.parse_args(["--goal", "do something", "--idea", "some idea"])

    # Specifying both --idea and --resume must fail
    with pytest.raises(SystemExit):
        parser.parse_args(["--idea", "some idea", "--resume", "run-123"])

    # Specifying neither must fail
    with pytest.raises(SystemExit):
        parser.parse_args([])

    # Specifying --idea alone succeeds
    args = parser.parse_args(["--idea", "Build auth module", "--tier", "3", "--force-full"])
    assert args.idea == "Build auth module"
    assert args.tier == 3
    assert args.force_full is True
    assert args.goal is None
    assert args.resume is None


@pytest.mark.asyncio
async def test_cli_min_mutation_score_bounds_and_validation(tmp_path: Path, capsys):
    """Verify --min-mutation-score accepts [0.0, 1.0] bounds and rejects out-of-range values."""
    mock_result = HarnessRunResult(
        task_id="t-bounds",
        status=JobStatus.COMPLETED,
        backend=BackendKind.NATIVE,
        summary="ok",
    )
    for valid_val in ("0.0", "1.0"):
        with patch("coding_harness.cli.CodingHarnessRunner") as mock_runner_cls:
            mock_runner_cls.return_value.run = AsyncMock(return_value=mock_result)
            rc = await run_cli(
                [
                    "--goal",
                    "Check bounds",
                    "--repo",
                    str(tmp_path),
                    "--min-mutation-score",
                    valid_val,
                    "--no-banner",
                ]
            )
        assert rc == 0

    for bad_val in ("1.5", "-0.1", "nan"):
        with patch("coding_harness.cli.HarnessConfig") as mock_cfg:
            rc = await run_cli(
                [
                    "--goal",
                    "Check bounds",
                    "--repo",
                    str(tmp_path),
                    "--min-mutation-score",
                    bad_val,
                    "--no-banner",
                ]
            )
            mock_cfg.assert_not_called()
        assert rc == 1
        assert "min_mutation_score must be finite and in [0.0, 1.0]" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_cli_main_idea_json_output(capsys):
    """Test CLI main with --idea and --json outputs clean JSON."""
    mock_run = PipelineRun(
        run_id="run-cli-001",
        idea="Build caching engine",
        tier="2",
        current_stage="STAGE_5_SLICES",
        last_committed_slice=2,
        worktree_path="/worktrees/wt",
        delivery_branch="feat/2026-11-19-caching",
        head_sha="sha12345",
        status="COMPLETED",
    )

    with patch("coding_harness.asdd.pipeline.ASDDPipeline.run", new_callable=AsyncMock) as mock_pipeline_run:
        mock_pipeline_run.return_value = mock_run

        exit_code = await main(["--idea", "Build caching engine", "--json", "--no-banner"])

    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["ok"] is True
    assert data["run_id"] == "run-cli-001"
    assert data["status"] == "COMPLETED"
    assert data["delivery_branch"] == "feat/2026-11-19-caching"


@pytest.mark.asyncio
async def test_tool_start_idea_pipeline_permissions():
    """Test Level-0 requirement and execution for tool_start_idea_pipeline."""
    # Denied for Level 1
    res_denied = await tool_start_idea_pipeline("Feature idea", permission_level=1)
    data_denied = json.loads(res_denied)
    assert data_denied["ok"] is False
    assert "ACCESO DENEGADO" in data_denied["error"]

    # Allowed for Level 0
    mock_run = PipelineRun(
        run_id="run-tool-001",
        idea="New feature",
        tier="2",
        current_stage="STAGE_5_SLICES",
        last_committed_slice=1,
        worktree_path="/worktrees/wt",
        delivery_branch="feat/new-feature",
        head_sha="head1234",
        status="COMPLETED",
    )

    with patch("coding_harness.asdd.pipeline.ASDDPipeline.run", new_callable=AsyncMock) as mock_pipeline_run:
        mock_pipeline_run.return_value = mock_run

        res_ok = await tool_start_idea_pipeline("New feature", permission_level=0)

    data_ok = json.loads(res_ok)
    assert data_ok["ok"] is True
    assert data_ok["run_id"] == "run-tool-001"
    assert data_ok["status"] == "COMPLETED"
    _, kwargs = mock_pipeline_run.call_args
    assert kwargs["enforce_mutation_gate"] is True
    assert kwargs["enable_adversarial_judge"] is True
    assert kwargs["strict_static_judge"] is False


def test_build_harness_task_enables_adversarial_gates_by_default(tmp_path: Path):
    """Runtime tasks built for Orion enable mutation gate and adversarial judge by default."""
    task = build_harness_task(goal="Harden guardrail parser", repo_path=str(tmp_path))
    assert task.config.run_mutation_gate is True
    assert task.config.run_adversarial_judge is True
    assert task.config.strict_static_judge is False
    assert task.config.run_ai_review is False

    disabled = build_harness_task(
        goal="Quick local fix",
        repo_path=str(tmp_path),
        run_mutation_gate=False,
        run_adversarial_judge=False,
    )
    assert disabled.config.run_mutation_gate is False
    assert disabled.config.run_adversarial_judge is False

    with pytest.raises(ValueError, match="run_mutation_gate must be a bool"):
        build_harness_task(goal="Bad flag", repo_path=str(tmp_path), run_mutation_gate="yes")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_tool_start_idea_pipeline_rejects_invalid_tier_and_force_full(tmp_path: Path):
    res_force = json.loads(
        await tool_start_idea_pipeline("New feature", repo_path=str(tmp_path), force_full="false")  # type: ignore[arg-type]
    )
    assert res_force["ok"] is False and res_force["status"] == "rejected"

    for bad_tier in (True, 0, 4):
        res_tier = json.loads(
            await tool_start_idea_pipeline("New feature", repo_path=str(tmp_path), tier=bad_tier)  # type: ignore[arg-type]
        )
        assert res_tier["ok"] is False and res_tier["status"] == "rejected"


def test_cli_parser_mutation_and_adversarial_flags_defaults_and_overrides():
    """Test --mutation-gate, --min-mutation-score, --adversarial-judge, and --strict-static."""
    parser = build_parser()

    defaults = parser.parse_args(["--goal", "Check defaults"])
    assert defaults.mutation_gate is False
    assert defaults.min_mutation_score == pytest.approx(0.80)
    assert defaults.adversarial_judge is False
    assert defaults.strict_static is False

    enabled = parser.parse_args(
        [
            "--goal",
            "Check overrides",
            "--mutation-gate",
            "--min-mutation-score",
            "0.92",
            "--adversarial-judge",
            "--strict-static",
        ]
    )
    assert enabled.mutation_gate is True
    assert enabled.min_mutation_score == pytest.approx(0.92)
    assert enabled.adversarial_judge is True
    assert enabled.strict_static is True


@pytest.mark.asyncio
async def test_cli_goal_wires_mutation_and_adversarial_flags_into_config(tmp_path, capsys):
    """Test --goal forwards mutation and adversarial flags into HarnessConfig."""
    captured_tasks = []

    class _FakeRunner:
        async def run(self, task, on_event=None):
            captured_tasks.append(task)
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                backend=BackendKind.NATIVE,
                summary="Done",
            )

    rc = await run_cli(
        [
            "--goal",
            "Harden parser",
            "--repo",
            str(tmp_path),
            "--no-worktree",
            "--mutation-gate",
            "--min-mutation-score",
            "0.90",
            "--adversarial-judge",
            "--strict-static",
            "--json",
        ],
        runner=_FakeRunner(),
    )
    assert rc == 0
    assert len(captured_tasks) == 1
    cfg = captured_tasks[0].config
    assert cfg.run_mutation_gate is True
    assert cfg.min_mutation_score == pytest.approx(0.90)
    assert cfg.run_adversarial_judge is True
    assert cfg.strict_static_judge is True

    # Invalid score fails closed cleanly
    rc_bad = await run_cli(
        ["--goal", "Bad score", "--repo", str(tmp_path), "--min-mutation-score", "1.5", "--json"],
        runner=_FakeRunner(),
    )
    assert rc_bad == 1
    err_payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert err_payload["ok"] is False


@pytest.mark.asyncio
async def test_cli_idea_and_resume_forward_mutation_and_judge_flags(tmp_path):
    """Test --idea and --resume forward min_mutation_score, enable_adversarial_judge, strict_static_judge."""
    mock_run = PipelineRun(
        run_id="run-cli-002",
        idea="Secure gateway",
        tier="2",
        current_stage="STAGE_5_SLICES",
        last_committed_slice=1,
        worktree_path=str(tmp_path),
        delivery_branch="feat/secure-gateway",
        head_sha="sha99999",
        status="COMPLETED",
    )

    with patch("coding_harness.asdd.pipeline.ASDDPipeline.run", new_callable=AsyncMock) as mock_pipeline_run:
        mock_pipeline_run.return_value = mock_run
        rc_idea = await run_cli(
            [
                "--idea",
                "Secure gateway",
                "--repo",
                str(tmp_path),
                "--min-mutation-score",
                "0.85",
                "--adversarial-judge",
                "--strict-static",
                "--json",
                "--no-banner",
            ]
        )
    assert rc_idea == 0
    _, kwargs_idea = mock_pipeline_run.call_args
    assert kwargs_idea["min_mutation_score"] == pytest.approx(0.85)
    assert kwargs_idea["enable_adversarial_judge"] is True
    assert kwargs_idea["strict_static_judge"] is True

    with (
        patch("coding_harness.store.HarnessStore.validate_resume_preconditions", return_value=(True, "ok", mock_run)),
        patch("coding_harness.asdd.pipeline.ASDDPipeline.run", new_callable=AsyncMock) as mock_resume_run,
    ):
        mock_resume_run.return_value = mock_run
        rc_resume = await run_cli(
            [
                "--resume",
                "run-cli-002",
                "--repo",
                str(tmp_path),
                "--min-mutation-score",
                "0.75",
                "--adversarial-judge",
                "--json",
                "--no-banner",
            ]
        )
    assert rc_resume == 0
    _, kwargs_resume = mock_resume_run.call_args
    assert kwargs_resume["min_mutation_score"] == pytest.approx(0.75)
    assert kwargs_resume["enable_adversarial_judge"] is True
    assert kwargs_resume["strict_static_judge"] is False
