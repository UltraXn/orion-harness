"""Unit tests for ASDD Stage 6: Pipeline Reporting, Telemetry & ODD Receipts (Slice 9)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from coding_harness.asdd.models import Decision, GoldfishFinding, PipelineRun, SliceSpec, SpecDoc
from coding_harness.asdd.report import (
    emit_pipeline_telemetry,
    format_pipeline_report,
    save_pipeline_report,
    stamp_odd_pipeline_receipts,
)
from coding_harness.contracts import MutationReport
from coding_harness.odd import ODDEngine


def test_format_pipeline_report():
    """Test generating comprehensive Markdown delivery report from pipeline execution state."""
    run = PipelineRun(
        run_id="run-rep-001",
        idea="Token bucket rate limiter",
        tier="2",
        current_stage="STAGE_5_SLICES",
        last_committed_slice=1,
        worktree_path="/worktrees/wt_test",
        delivery_branch="feat/2026-11-19-token-bucket",
        head_sha="abcdef1234567890abcdef1234567890abcdef12",
        status="COMPLETED",
    )

    decisions = [
        Decision(
            decision_id="dec-1",
            run_id="run-rep-001",
            question="Storage engine?",
            options=["Redis", "Memory"],
            selected_option="Memory",
            rationale="Single-node efficiency",
            arbiter_status="ACCEPTED",
            needs_review=False,
            adr_path="docs/adr/0001-storage-engine.md",
        )
    ]

    slices = [
        SliceSpec(
            index=0,
            title="Core Bucket",
            goal="Bucket struct",
            files_to_create=["bucket.py"],
            files_to_modify=[],
            test_file="tests/test_bucket.py",
            estimated_loc=100,
        )
    ]

    spec = SpecDoc(
        title="Token Bucket Limiter",
        goals=["Rate limiting"],
        non_goals=[],
        glossary={},
        contracts=["Zero drops"],
        gherkin_scenarios=[],
        observability_signals=[],
        slices=slices,
        raw_markdown="# Spec\n",
    )

    mut_reports = {
        0: MutationReport(
            total_mutants=10,
            killed_mutants=9,
            survived_mutants=1,
            timeout_mutants=0,
            score=0.9,
            results=[],
        )
    }

    findings = [
        GoldfishFinding(
            lens="zoom_out",
            severity="MINOR",
            file_path="spec.md",
            line_range="L10",
            finding="Suggestion",
            recommendation="Rec",
            action="PROPOSE FIX",
        )
    ]

    report = format_pipeline_report(
        run=run,
        spec=spec,
        decisions=decisions,
        mutation_reports=mut_reports,
        goldfish_findings=findings,
    )

    assert "# ASDD Pipeline Delivery Report: Token bucket rate limiter" in report
    assert "run-rep-001" in report
    assert "COMPLETED" in report
    assert "docs/adr/0001-storage-engine.md" in report
    assert "Score: 0.90" in report
    assert "zoom_out" in report
    assert "\r" not in report


def test_save_pipeline_report(tmp_path: Path):
    """Test persisting pipeline report to review directory with clean UTF-8 LF."""
    report_content = "# Report\n\nAll green.\n"
    out_dir = tmp_path / "docs" / "reviews"

    path = save_pipeline_report(report_content, run_id="run-test-rep", output_dir=out_dir)

    assert path.exists()
    assert path.name == "asdd_report_run-test-rep.md"
    content = path.read_text(encoding="utf-8")
    assert "\r" not in content
    assert "All green." in content


def test_stamp_odd_pipeline_receipts(tmp_path: Path):
    """Test stamping verified receipts into ODD ledger."""
    odd_engine = ODDEngine(workspace_root=tmp_path)
    ledger_path = odd_engine.create_ledger(feature_name="rate-limiter", tier=2, branch="feat/rate-limiter")

    run = PipelineRun(
        run_id="run-1",
        idea="Rate limiter",
        tier="2",
        current_stage="STAGE_5_SLICES",
        last_committed_slice=1,
        worktree_path=str(tmp_path),
        delivery_branch="feat/rate-limiter",
        head_sha="head123",
        status="COMPLETED",
    )

    receipts = {
        "Judgment Day 3-Lens": {
            "resultado": "head123 verified",
            "estado": "✅ Aprobado",
        }
    }

    stamped_content = stamp_odd_pipeline_receipts(
        ledger_path=ledger_path,
        run=run,
        receipts=receipts,
        workspace_root=tmp_path,
    )

    assert "head123" in stamped_content
    assert ledger_path.read_text(encoding="utf-8") == stamped_content


def test_emit_pipeline_telemetry():
    """Test emitting telemetry span for ASDD pipeline run."""
    run = PipelineRun(
        run_id="run-tel-1",
        idea="Rate limiter",
        tier="2",
        current_stage="STAGE_5_SLICES",
        last_committed_slice=2,
        worktree_path="/wt",
        delivery_branch="feat/branch",
        head_sha="sha1",
        status="COMPLETED",
    )

    import sys
    import types
    fake_tel = types.ModuleType("telemetry")
    with patch.dict(sys.modules, {"telemetry": fake_tel}), patch.object(fake_tel, "span", create=True) as mock_span:
        mock_ctx = MagicMock()
        mock_span.return_value.__enter__.return_value = mock_ctx

        emit_pipeline_telemetry(run, duration_secs=120.5, total_slices=3, passed_slices=3)

        mock_span.assert_called_once()
        args, kwargs = mock_span.call_args
        assert args[0] == "asdd"
        assert args[1] == "pipeline_run"
        assert kwargs["run_id"] == "run-tel-1"
        assert kwargs["status"] == "COMPLETED"
