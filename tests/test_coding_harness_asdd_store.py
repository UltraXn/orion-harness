import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from coding_harness.asdd._llm import call_structured_llm
from coding_harness.asdd.models import (
    Decision,
    GoldfishFinding,
    PipelineRun,
    SliceSpec,
    SpecDoc,
)
from coding_harness.store import CodingJobStore


def test_asdd_models_instantiation():
    slice_spec = SliceSpec(
        index=1,
        title="Slice 1",
        goal="First slice",
        files_to_create=["pkg/a.py"],
        files_to_modify=[],
        test_file="tests/test_a.py",
        estimated_loc=120,
    )
    assert slice_spec.index == 1
    assert slice_spec.dependencies == []

    spec_doc = SpecDoc(
        title="My Feature",
        goals=["Goal 1"],
        non_goals=["Non Goal 1"],
        glossary={"Term": "Def"},
        contracts=["Contract 1"],
        gherkin_scenarios=["Scenario: Ok"],
        observability_signals=["signal 1"],
        slices=[slice_spec],
        raw_markdown="# Spec",
    )
    assert spec_doc.title == "My Feature"

    finding = GoldfishFinding(
        lens="zoom_out",
        severity="Major",
        file_path="pkg/a.py",
        line_range="10-15",
        finding="Overengineered",
        recommendation="Simplify",
        action="PROPOSE FIX",
    )
    assert finding.action == "PROPOSE FIX"

    decision = Decision(
        decision_id="d1",
        run_id="run_1",
        question="Which db?",
        options=["SQLite", "Postgres"],
        selected_option="SQLite",
        rationale="Embedded and zero-config",
        arbiter_status="approved",
        needs_review=False,
    )
    assert decision.selected_option == "SQLite"

    run = PipelineRun(
        run_id="run_1",
        idea="My idea",
        tier="Tier 2",
        current_stage="1_elicit",
        last_committed_slice=0,
        worktree_path="worktrees/test_worktree",
        delivery_branch="feat/idea",
        head_sha="head12345",
        locked_test_hashes={"tests/test_a.py": "hash_a"},
    )
    assert run.status == "IN_PROGRESS"


@pytest.mark.asyncio
async def test_llm_call_structured_options():
    with patch("coding_harness.llm.HybridInferenceEngine.chat_completion", new_callable=AsyncMock) as mock_comp:
        mock_comp.return_value = {
            "choices": [{"message": {"content": '{"result": "ok"}'}}],
        }

        res = await call_structured_llm(
            system_prompt="You are a reviewer",
            user_prompt="Review this",
            timeout=45.0,
        )
        assert res == {"result": "ok"}
        assert mock_comp.call_count == 1
        _, kwargs = mock_comp.call_args
        assert kwargs.get("strict_provider") is True
        assert kwargs.get("allow_emergency_recovery") is False
        assert kwargs.get("timeout_override") == 45.0


def test_coding_job_store_pipeline_runs_and_decisions(tmp_path: Path):
    db_file = tmp_path / "test_store.db"
    store = CodingJobStore(db_file)

    run = PipelineRun(
        run_id="run_100",
        idea="Build a feature",
        tier="Tier 2",
        current_stage="2_spec",
        last_committed_slice=1,
        worktree_path=str(tmp_path / "worktree"),
        delivery_branch="feat/feature-100",
        head_sha="sha_commit_1",
        locked_test_hashes={"tests/test_x.py": "sha_x"},
        status="IN_PROGRESS",
    )

    store.save_pipeline_run(run)
    retrieved = store.get_pipeline_run("run_100")
    assert retrieved is not None
    assert retrieved.run_id == "run_100"
    assert retrieved.current_stage == "2_spec"
    assert retrieved.locked_test_hashes == {"tests/test_x.py": "sha_x"}

    # Update run
    run.current_stage = "5b_harness"
    run.last_committed_slice = 2
    store.save_pipeline_run(run)
    updated = store.get_pipeline_run("run_100")
    assert updated is not None
    assert updated.current_stage == "5b_harness"
    assert updated.last_committed_slice == 2

    # Decisions
    d1 = Decision(
        decision_id="dec_1",
        run_id="run_100",
        question="Use async?",
        options=["Yes", "No"],
        selected_option="Yes",
        rationale="Non-blocking IO",
        arbiter_status="approved",
        needs_review=False,
    )
    store.save_decision(d1)
    decisions = store.get_decisions_for_run("run_100")
    assert len(decisions) == 1
    assert decisions[0].question == "Use async?"
    assert decisions[0].options == ["Yes", "No"]


def test_store_validate_resume_preconditions(tmp_path: Path):
    db_file = tmp_path / "test_resume.db"
    store = CodingJobStore(db_file)

    worktree_dir = tmp_path / "worktree"
    worktree_dir.mkdir(parents=True, exist_ok=True)
    test_file = worktree_dir / "tests" / "test_foo.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    content = b"def test_foo(): pass\n"
    test_file.write_bytes(content)
    test_hash = hashlib.sha256(content).hexdigest()

    run = PipelineRun(
        run_id="run_resume",
        idea="Resume idea",
        tier="Tier 3",
        current_stage="5a_test_author",
        last_committed_slice=1,
        worktree_path=str(worktree_dir),
        delivery_branch="feat/resume",
        head_sha="valid_head_sha",
        locked_test_hashes={"tests/test_foo.py": test_hash},
        status="IN_PROGRESS",
    )
    store.save_pipeline_run(run)

    # 1. Non-existent run
    ok, msg, r = store.validate_resume_preconditions("invalid_id", worktree_dir, current_head_sha="valid_head_sha")
    assert ok is False
    assert "not found" in msg

    # 2. Valid run with matching HEAD and hashes
    ok, msg, r = store.validate_resume_preconditions("run_resume", worktree_dir, current_head_sha="valid_head_sha")
    assert ok is True
    assert r is not None

    # 3. HEAD mismatch
    ok, msg, r = store.validate_resume_preconditions("run_resume", worktree_dir, current_head_sha="different_sha")
    assert ok is False
    assert "HEAD mismatch" in msg

    # 4. Locked test corrupted
    test_file.write_bytes(b"corrupted\n")
    ok, msg, r = store.validate_resume_preconditions("run_resume", worktree_dir, current_head_sha="valid_head_sha")
    assert ok is False
    assert "Locked file mismatch" in msg
