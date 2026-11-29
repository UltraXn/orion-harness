"""Unit tests for ASDD Stage 1: Elicitation and ADR Generation (Slice 4)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from coding_harness.asdd.adr import (
    format_adr_document,
    save_adr_document,
    save_all_adrs,
)
from coding_harness.asdd.elicit import (
    DecisionArbiter,
    LLMDecisionArbiter,
    elicit_and_arbitrate,
    generate_architectural_questions,
)
from coding_harness.asdd.models import Decision


@pytest.mark.asyncio
async def test_llm_decision_arbiter_high_confidence():
    """Test LLMDecisionArbiter accepting a decision with high confidence."""
    mock_payload = {
        "selected_option": "SQLite WAL",
        "rationale": "Built-in, zero network hops, WAL mode handles concurrency safely.",
        "confidence": 0.95,
    }

    arbiter = LLMDecisionArbiter(run_id="run-test-001")
    assert isinstance(arbiter, DecisionArbiter)

    with patch("coding_harness.asdd.elicit.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = mock_payload

        decision = await arbiter.decide(
            question="Which persistence engine should be used for store?",
            options=["SQLite WAL", "PostgreSQL", "In-memory dict"],
            context="Local coding harness running on single-node machine.",
        )

    assert isinstance(decision, Decision)
    assert decision.run_id == "run-test-001"
    assert decision.selected_option == "SQLite WAL"
    assert decision.needs_review is False
    assert decision.arbiter_status == "ACCEPTED"
    assert "Built-in" in decision.rationale


@pytest.mark.asyncio
async def test_llm_decision_arbiter_low_confidence_needs_review():
    """Test LLMDecisionArbiter flagging decision as needs_review when confidence is low."""
    mock_payload = {
        "selected_option": "Option A",
        "rationale": "Not enough context to know if Option A or Option B is strictly better.",
        "confidence": 0.55,
    }

    arbiter = LLMDecisionArbiter(run_id="run-test-002")

    with patch("coding_harness.asdd.elicit.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = mock_payload

        decision = await arbiter.decide(
            question="Should we support distributed multi-cluster lock?",
            options=["Option A", "Option B"],
            context="Ambiguous requirement.",
        )

    assert decision.needs_review is True
    assert decision.arbiter_status == "NEEDS_REVIEW"
    assert decision.selected_option == "Option A"


@pytest.mark.asyncio
async def test_generate_architectural_questions():
    """Test generating structured architectural questions from idea and codebase context."""
    mock_questions = [
        {
            "question": "Which concurrency model should the mutation runner use?",
            "options": ["asyncio.gather with ProcessPoolExecutor", "multiprocessing.Queue"],
            "impact": "Worker isolation and timeout termination reliability.",
            "context": "Needs disposable worktree copies.",
        },
        {
            "question": "Where should locked test hashes be stored?",
            "options": ["SQLite store table", "HarnessTask field"],
            "impact": "Persisted verification between stages.",
            "context": "ASDD Stage 3 verifier check.",
        },
    ]

    with patch("coding_harness.asdd.elicit.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {"questions": mock_questions}

        questions = await generate_architectural_questions(
            idea="Build an autonomous testing harness",
            codebase_context="Module coding_harness exists with safety and verifier.",
        )

    assert len(questions) == 2
    assert questions[0]["question"] == "Which concurrency model should the mutation runner use?"
    assert len(questions[0]["options"]) == 2


@pytest.mark.asyncio
async def test_elicit_and_arbitrate_flow():
    """Test full elicitation and arbitration pipeline flow."""
    mock_questions = [
        {
            "question": "Protocol format?",
            "options": ["JSON-RPC", "Protocol Buffers"],
            "impact": "Inter-process serialization speed and typing.",
            "context": "Local socket communication.",
        }
    ]

    arbiter = LLMDecisionArbiter(run_id="run-flow-003")

    with patch("coding_harness.asdd.elicit.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        # First call generates questions, second call arbitrates
        mock_llm.side_effect = [
            {"questions": mock_questions},
            {
                "selected_option": "JSON-RPC",
                "rationale": "Simpler stdlib integration without protoc compilation step.",
                "confidence": 0.90,
            },
        ]

        decisions = await elicit_and_arbitrate(
            idea="Implement IPC channel",
            codebase_context="Python 3.12 codebase.",
            run_id="run-flow-003",
            arbiter=arbiter,
        )

    assert len(decisions) == 1
    assert decisions[0].run_id == "run-flow-003"
    assert decisions[0].selected_option == "JSON-RPC"
    assert decisions[0].needs_review is False


def test_format_and_save_adr_document(tmp_path: Path):
    """Test formatting and saving an ADR document to markdown with metadata and slug."""
    decision = Decision(
        decision_id="dec-001",
        run_id="run-test",
        question="Which parser should be used for AST mutation?",
        options=["ast stdlib", "LibCST"],
        selected_option="ast stdlib",
        rationale="Built into Python stdlib, zero extra dependencies, native Unparser.",
        arbiter_status="ACCEPTED",
        needs_review=False,
    )

    formatted = format_adr_document(decision, index=1)
    assert "# ADR-0001: Which parser should be used for AST mutation?" in formatted
    assert "## Context and Problem Statement" in formatted
    assert "## Decision Outcome" in formatted
    assert "Chosen option: **ast stdlib**" in formatted
    assert "Status: **Accepted**" in formatted
    assert "dec-001" in formatted

    # Test saving
    adr_dir = tmp_path / "docs" / "adr"
    saved_file = save_adr_document(decision, adr_dir=adr_dir, index=1)

    assert saved_file.exists()
    assert saved_file.name == "0001-which-parser-should-be-used-for-ast-mutation.md"
    assert decision.adr_path == str(saved_file)

    content = saved_file.read_text(encoding="utf-8")
    assert "\r" not in content  # LF only
    assert "Built into Python stdlib" in content


def test_save_all_adrs_auto_indexing(tmp_path: Path):
    """Test saving multiple ADRs with automatic index incrementation."""
    adr_dir = tmp_path / "docs" / "adr"

    d1 = Decision(
        decision_id="d-1",
        run_id="run-test",
        question="Choice 1",
        options=["A", "B"],
        selected_option="A",
        rationale="Rat 1",
        arbiter_status="ACCEPTED",
        needs_review=False,
    )
    d2 = Decision(
        decision_id="d-2",
        run_id="run-test",
        question="Choice 2",
        options=["X", "Y"],
        selected_option="X",
        rationale="Rat 2",
        arbiter_status="NEEDS_REVIEW",
        needs_review=True,
    )

    paths = save_all_adrs([d1, d2], adr_dir=adr_dir)
    assert len(paths) == 2
    assert paths[0].name.startswith("0001-")
    assert paths[1].name.startswith("0002-")
    assert d1.adr_path == str(paths[0])
    assert d2.adr_path == str(paths[1])
