"""Unit tests for ASDD Stage 2: Spec Drafting, Probe & ODD Ledger (Slice 5)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from coding_harness.asdd.models import Decision, SliceSpec, SpecDoc
from coding_harness.asdd.probe import (
    build_grounded_glossary,
    extract_ast_symbols,
    scan_codebase_symbols,
)
from coding_harness.asdd.spec import (
    HumanReviewNotifier,
    format_spec_markdown,
    generate_spec_doc,
    save_spec_and_create_ledger,
)


def test_probe_extract_ast_symbols(tmp_path: Path):
    """Test extracting class and function symbols with docstrings using AST."""
    sample_file = tmp_path / "module_a.py"
    sample_file.write_text(
        '"""Module docstring."""\n\n'
        "class SafeRunner:\n"
        '    """Executes tasks in isolated workspaces."""\n'
        "    def run(self) -> None:\n"
        "        pass\n\n"
        "def verify_checksum(data: bytes) -> str:\n"
        '    """Computes SHA-256 hash."""\n'
        "    return 'hash'\n",
        encoding="utf-8",
    )

    symbols = extract_ast_symbols(sample_file)
    assert "SafeRunner" in symbols
    assert "Executes tasks" in symbols["SafeRunner"]
    assert "verify_checksum" in symbols
    assert "Computes SHA-256" in symbols["verify_checksum"]


def test_probe_scan_and_build_glossary(tmp_path: Path):
    """Test scanning a workspace directory and filtering domain terms for an idea."""
    sub_dir = tmp_path / "pkg"
    sub_dir.mkdir()
    (sub_dir / "service.py").write_text(
        'class MutationEngine:\n    """Applies AST mutations to test suites."""\n    pass\n',
        encoding="utf-8",
    )

    symbols = scan_codebase_symbols(tmp_path)
    assert "MutationEngine" in symbols

    glossary = build_grounded_glossary(symbols, idea="Add AST mutation analysis engine")
    assert "MutationEngine" in glossary
    assert "AST mutations" in glossary["MutationEngine"]


def test_format_spec_markdown():
    """Test converting SpecDoc dataclass into formatted markdown."""
    slices = [
        SliceSpec(
            index=0,
            title="Prerequisites",
            goal="Add basic types",
            files_to_create=["types.py"],
            files_to_modify=[],
            test_file="tests/test_types.py",
            estimated_loc=120,
        )
    ]
    spec = SpecDoc(
        title="Autonomous Spec-Driven Pipeline",
        goals=["Zero manual prompt-engineering", "Deterministic verification"],
        non_goals=["Replacing CI completely"],
        glossary={"AST": "Abstract Syntax Tree representation"},
        contracts=["All slices must have tests before implementation"],
        gherkin_scenarios=["Given an idea When pipeline starts Then spec is drafted"],
        observability_signals=["pipeline_run_duration_seconds"],
        slices=slices,
        raw_markdown="",
    )

    md = format_spec_markdown(spec)
    assert "# Autonomous Spec-Driven Pipeline" in md
    assert "## Goals" in md
    assert "## Non-Goals" in md
    assert "## Domain Glossary" in md
    assert "## Architecture Contracts & Invariants" in md
    assert "## Implementation Slices (< 400 LOC)" in md
    assert "Prerequisites" in md
    assert "tests/test_types.py" in md
    assert "\r" not in md  # LF only


@pytest.mark.asyncio
async def test_generate_spec_doc():
    """Test generating SpecDoc using structured LLM call."""
    mock_llm_response = {
        "title": "Autonomous ASDD Pipeline",
        "goals": ["Automate idea to PR"],
        "non_goals": ["Autonomous production deployment"],
        "contracts": ["Strict TDD required"],
        "gherkin_scenarios": ["Scenario: Valid Idea generates Spec"],
        "observability_signals": ["asdd_pipeline_latency"],
        "slices": [
            {
                "index": 0,
                "title": "Core Types",
                "goal": "Define data models",
                "files_to_create": ["models.py"],
                "files_to_modify": [],
                "test_file": "tests/test_models.py",
                "estimated_loc": 150,
                "dependencies": [],
            }
        ],
    }

    with patch("coding_harness.asdd.spec.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = mock_llm_response

        spec = await generate_spec_doc(
            idea="Autonomous ASDD pipeline",
            decisions=[],
            glossary={"ASDD": "Autonomous Spec-Driven Development"},
        )

    assert isinstance(spec, SpecDoc)
    assert spec.title == "Autonomous ASDD Pipeline"
    assert len(spec.slices) == 1
    assert spec.slices[0].title == "Core Types"
    assert "ASDD" in spec.glossary
    assert "# Autonomous ASDD Pipeline" in spec.raw_markdown


@pytest.mark.asyncio
async def test_save_spec_and_create_ledger(tmp_path: Path):
    """Test saving spec markdown and creating ODD ledger in isolated workspace."""
    spec = SpecDoc(
        title="Test Feature Pipeline",
        goals=["Goal 1"],
        non_goals=["Non Goal 1"],
        glossary={"Term": "Def"},
        contracts=["Contract 1"],
        gherkin_scenarios=["Scenario 1"],
        observability_signals=["Metric 1"],
        slices=[],
        raw_markdown="# Test Feature Pipeline\n",
    )

    notifier_mock = AsyncMock(spec=HumanReviewNotifier)

    decision_unreviewed = Decision(
        decision_id="dec-test",
        run_id="run-1",
        question="Review needed?",
        options=["Yes", "No"],
        selected_option="Yes",
        rationale="Uncertain",
        arbiter_status="NEEDS_REVIEW",
        needs_review=True,
    )

    spec_path, ledger_path = await save_spec_and_create_ledger(
        spec=spec,
        slug="test-feature-pipeline",
        workspace_root=tmp_path,
        tier=2,
        branch="feat/test-branch",
        decisions=[decision_unreviewed],
        review_notifier=notifier_mock,
    )

    # Verifies review notifier called
    notifier_mock.notify_review_needed.assert_awaited_once_with(decision_unreviewed)

    # Verifies spec file
    assert spec_path.exists()
    assert spec_path.parent == tmp_path / "docs" / "specs"
    assert "test-feature-pipeline.md" in spec_path.name
    spec_content = spec_path.read_text(encoding="utf-8")
    assert "\r" not in spec_content
    assert "# Test Feature Pipeline" in spec_content

    # Verifies ledger file
    assert ledger_path.exists()
    assert ledger_path.parent == tmp_path / ".superpowers" / "odd"
    assert "test-feature-pipeline.md" in ledger_path.name
    ledger_content = ledger_path.read_text(encoding="utf-8")
    assert "\r" not in ledger_content
    assert "test-feature-pipeline" in ledger_content
