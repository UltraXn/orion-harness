"""Unit tests for ASDD Stage 3: Autonomous Goldfish Reviews (Slice 6)."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from coding_harness.asdd.goldfish import (
    load_rubric,
    reconcile_goldfish_findings,
    run_goldfish_lens,
    run_goldfish_review,
)
from coding_harness.asdd.models import GoldfishFinding


def test_rubrics_exist_and_load():
    """Test loading standard markdown rubrics for all 4 Goldfish lenses."""
    for lens in ["zoom_out", "comprehension", "design_critic", "implementation_readiness"]:
        rubric = load_rubric(lens)
        assert len(rubric) > 50
        assert "evaluation criteria" in rubric.lower() or "lens" in rubric.lower()


@pytest.mark.asyncio
async def test_run_goldfish_lens_success():
    """Test evaluating a spec through a single Goldfish lens."""
    mock_payload = {
        "findings": [
            {
                "lens": "zoom_out",
                "severity": "MAJOR",
                "file_path": "docs/specs/spec.md",
                "line_range": "L40-L60",
                "finding": "Redundant data structures duplicate existing store tables.",
                "recommendation": "Reuse store.pipeline_runs table instead of new sqlite table.",
                "action": "PROPOSE FIX",
            }
        ]
    }

    with patch("coding_harness.asdd.goldfish.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = mock_payload

        findings = await run_goldfish_lens(
            lens_name="zoom_out",
            rubric_content="Zoom Out Rubric",
            spec_markdown="# Spec Title\n\nSome spec content",
        )

    assert len(findings) == 1
    assert isinstance(findings[0], GoldfishFinding)
    assert findings[0].lens == "zoom_out"
    assert findings[0].severity == "MAJOR"
    assert findings[0].action == "PROPOSE FIX"


@pytest.mark.asyncio
async def test_run_goldfish_review_concurrency_and_reconciliation():
    """Test orchestrating 4 lenses in parallel with max_concurrency=2 and reconciliation."""
    active_concurrent_calls = 0
    max_observed_concurrent = 0

    async def mock_call(*args, **kwargs):
        nonlocal active_concurrent_calls, max_observed_concurrent
        active_concurrent_calls += 1
        if active_concurrent_calls > max_observed_concurrent:
            max_observed_concurrent = active_concurrent_calls
        await asyncio.sleep(0.05)
        active_concurrent_calls -= 1
        return {
            "findings": [
                {
                    "lens": "mock_lens",
                    "severity": "MINOR",
                    "file_path": "docs/specs/spec.md",
                    "line_range": "L10",
                    "finding": "Minor typo in glossary.",
                    "recommendation": "Fix spelling.",
                    "action": "PROPOSE FIX",
                }
            ]
        }

    with patch("coding_harness.asdd.goldfish.call_structured_llm", side_effect=mock_call):
        findings = await run_goldfish_review(
            spec_markdown="# Spec Markdown\n\nContent",
            max_concurrency=2,
        )

    assert max_observed_concurrent <= 2
    assert len(findings) >= 1


def test_reconcile_goldfish_findings_deduplication():
    """Test reconciling duplicate or overlapping findings across lenses."""
    f1 = GoldfishFinding(
        lens="zoom_out",
        severity="MAJOR",
        file_path="spec.md",
        line_range="L20-L30",
        finding="Redundant schema definition.",
        recommendation="Reuse existing schema.",
        action="PROPOSE FIX",
    )
    f2 = GoldfishFinding(
        lens="design_critic",
        severity="MAJOR",
        file_path="spec.md",
        line_range="L20-L30",
        finding="Redundant schema definition.",
        recommendation="Reuse existing schema.",
        action="PROPOSE FIX",
    )
    f3 = GoldfishFinding(
        lens="comprehension",
        severity="MINOR",
        file_path="spec.md",
        line_range="L5",
        finding="Undefined acronym ASDD.",
        recommendation="Define ASDD in glossary.",
        action="PROPOSE FIX",
    )

    reconciled = reconcile_goldfish_findings([f1, f2, f3])
    # The two duplicate findings for L20-L30 should be deduplicated
    assert len(reconciled) == 2
