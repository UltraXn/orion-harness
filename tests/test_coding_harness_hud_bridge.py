from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from coding_harness.contracts import EventKind, HarnessConfig, HarnessEvent, HarnessTask, JobStatus
from coding_harness.hud_bridge import HUD_STALE_FALLBACK_SECS, HarnessHudBridge
from coding_harness.loop import CodingHarnessRunner
from coding_harness.approvals import HudApprovalRegistry


def test_hud_stale_fallback_secs_constant() -> None:
    assert HUD_STALE_FALLBACK_SECS == 10.0


def test_on_harness_event_emits_redacted_coding_harness_span(tmp_path: Path) -> None:
    ingested: list[dict[str, Any]] = []
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db")
    bridge = HarnessHudBridge(
        registry=reg,
        is_hud_online=lambda: True,
        telemetry_ingest=lambda spans: (ingested.extend(spans) or len(spans)),
    )
    ev = HarnessEvent(
        kind=EventKind.TOOL_RESULT,
        step=2,
        message="Executed pytest with Bearer top-secret-tok",
        payload={"tool": "run_cmd", "ok": True},
    )
    bridge.on_harness_event("job-99", ev)
    assert len(ingested) == 1
    span = ingested[0]
    assert span["kind"] == "coding_harness"
    assert "top-secret-tok" not in str(span)
    assert span["status"] == "ok"
    assert span["trace_id"] == "job-99"
    assert span["node"] == "desktop"
    assert span["caller"] == "coding_harness"
    assert span["name"] == "tool_result:2"
    assert span["error_type"] is None
    assert span["error_msg"] is None


def test_on_harness_event_filters_non_span_kinds_and_formats_errors(tmp_path: Path) -> None:
    ingested: list[dict[str, Any]] = []
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db")
    bridge = HarnessHudBridge(
        registry=reg,
        is_hud_online=lambda: True,
        telemetry_ingest=lambda spans: (ingested.extend(spans) or len(spans)),
    )

    # Non-emitted event kinds
    for non_emitted in (
        EventKind.STEP_START,
        EventKind.THOUGHT,
        EventKind.TOOL_CALL,
        EventKind.CHECKPOINT,
        EventKind.STATUS_CHANGE,
    ):
        bridge.on_harness_event("job-1", HarnessEvent(kind=non_emitted, step=1, message="ignore"))
    assert len(ingested) == 0

    # Failed verify result
    bridge.on_harness_event(
        "job-1",
        HarnessEvent(
            kind=EventKind.VERIFY_RESULT,
            step=3,
            message="Verification failed with Bearer secret-abc-12345678",
            payload={"passed": False, "secret_key": "Bearer raw-token-12345678"},
        ),
    )
    assert len(ingested) == 1
    err_span = ingested[0]
    assert err_span["status"] == "error"
    assert err_span["error_type"] == "HarnessError"
    assert "secret-abc" not in str(err_span["error_msg"])
    assert "raw-token-123" not in str(err_span["attrs"])

    # Generic error
    bridge.on_harness_event(
        "job-1",
        HarnessEvent(kind=EventKind.ERROR, step=4, message="Boom"),
    )
    assert len(ingested) == 2
    assert ingested[1]["status"] == "error"
    assert ingested[1]["name"] == "error:4"

    # Done
    bridge.on_harness_event(
        "job-1",
        HarnessEvent(kind=EventKind.DONE, step=5, message="Completed successfully"),
    )
    assert len(ingested) == 3
    assert ingested[2]["status"] == "ok"
    assert ingested[2]["name"] == "done:5"


@pytest.mark.asyncio
async def test_on_job_notify_silences_non_terminal_and_forwards_terminal(tmp_path: Path) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db")

    async def _discord(evt: str, payload: dict[str, Any]) -> None:
        sent.append((evt, payload))

    bridge = HarnessHudBridge(registry=reg, is_hud_online=lambda: True, discord_notify=_discord)
    await bridge.on_job_notify("status_change", {"job_id": "j1", "status": JobStatus.RUNNING.value})
    assert sent == []

    await bridge.on_job_notify("job_finished", {"job_id": "j1", "status": JobStatus.COMPLETED.value, "summary": "ok"})
    assert len(sent) == 1
    assert sent[0][1]["status"] == "completed"


@pytest.mark.asyncio
async def test_request_approval_triggers_discord_fallback_when_hud_offline(tmp_path: Path) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db", default_ttl_secs=0.2)

    async def _discord(evt: str, payload: dict[str, Any]) -> None:
        sent.append((evt, payload))
        reg.resolve(payload["token_id"], approve=True, decided_by="discord")

    bridge = HarnessHudBridge(registry=reg, is_hud_online=lambda: False, discord_notify=_discord)
    approved = await bridge.request_approval(job_id="j2", action_type="git_auto_commit", summary="Commit 3 files")
    assert approved is True
    assert len(sent) == 1
    assert sent[0][0] == "approval_fallback"
    assert sent[0][1]["token_id"] is not None


@pytest.mark.asyncio
async def test_request_approval_hud_online_direct_approval(tmp_path: Path) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db", default_ttl_secs=0.5)

    async def _discord(evt: str, payload: dict[str, Any]) -> None:
        sent.append((evt, payload))

    bridge = HarnessHudBridge(registry=reg, is_hud_online=lambda: True, discord_notify=_discord)

    async def _hud_approve_task() -> None:
        await asyncio.sleep(0.05)
        pending = reg.list_pending()
        assert len(pending) == 1
        reg.resolve(pending[0].token_id, approve=True, decided_by="gpui_hud")

    _task = asyncio.create_task(_hud_approve_task())
    approved = await bridge.request_approval(job_id="j3", action_type="git_auto_commit", summary="Commit file")
    await _task
    assert approved is True
    assert sent == []  # No Discord fallback sent because HUD was online and responded


@pytest.mark.asyncio
async def test_request_approval_denied_or_expired_returns_false(tmp_path: Path) -> None:
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db", default_ttl_secs=0.1)
    bridge = HarnessHudBridge(registry=reg, is_hud_online=lambda: True)

    # Denied
    async def _deny_task() -> None:
        await asyncio.sleep(0.02)
        pending = reg.list_pending()
        if pending:
            reg.resolve(pending[0].token_id, approve=False, decided_by="gpui_hud")

    _deny_t = asyncio.create_task(_deny_task())
    approved = await bridge.request_approval(job_id="j4", action_type="git_auto_commit", summary="Denied action")
    await _deny_t
    assert approved is False

    # Expired
    approved_expired = await bridge.request_approval(
        job_id="j5", action_type="git_auto_commit", summary="Expired action"
    )
    assert approved_expired is False


@pytest.mark.asyncio
async def test_loop_approval_gate_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify that approval_gate in loop blocks commit when False and emits CHECKPOINT event
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "file.txt").write_text("hello", encoding="utf-8")

    from coding_harness.contracts import BackendKind, HarnessRunResult

    # Mock git operations
    async def _mock_get_changed_files(w: Path) -> list[str]:
        return ["file.txt"]

    async def _mock_get_diff(w: Path) -> tuple[str, bool]:
        return ("diff --git ...", False)

    committed = []

    async def _mock_commit_changes(w: Path, files: list[str], msg: str) -> dict[str, Any]:
        committed.append((files, msg))
        return {"ok": True, "commit_sha": "abc1234"}

    monkeypatch.setattr("coding_harness.loop.get_changed_files", _mock_get_changed_files)
    monkeypatch.setattr("coding_harness.loop.get_diff", _mock_get_diff)
    monkeypatch.setattr("coding_harness.loop.commit_changes", _mock_commit_changes)

    class _DummyBackend:
        async def is_available(self) -> tuple[bool, str]:
            return (True, "ok")

        async def execute(self, task: Any, workdir: Any, **kwargs: Any) -> HarnessRunResult:
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                backend=BackendKind.NATIVE,
                iterations_used=1,
                changed_files=["file.txt"],
            )

    gate_calls = []

    async def _denying_gate(job_id: str, action: str, summary: str) -> bool:
        gate_calls.append((job_id, action, summary))
        return False

    events: list[HarnessEvent] = []
    runner = CodingHarnessRunner(
        backend_overrides={BackendKind.NATIVE: _DummyBackend()},
        approval_gate=_denying_gate,
    )
    task = HarnessTask(
        task_id="t-denied",
        goal="Do something",
        repo_path=str(repo),
        config=HarnessConfig(auto_commit=True, run_verifier=False, use_worktree=False),
    )
    res = await runner.run(task, on_event=events.append)
    assert res.status == JobStatus.COMPLETED
    assert res.commit_sha is None
    assert committed == []
    assert len(gate_calls) == 1
    assert gate_calls[0] == ("t-denied", "git_auto_commit", "Do something")

    # Check that CHECKPOINT event was emitted
    checkpoint_events = [e for e in events if e.kind == EventKind.CHECKPOINT]
    assert any("Commit skipped: human approval denied or expired" in e.message for e in checkpoint_events)

    # Now with approving gate
    async def _approving_gate(job_id: str, action: str, summary: str) -> bool:
        return True

    runner_approved = CodingHarnessRunner(
        backend_overrides={BackendKind.NATIVE: _DummyBackend()},
        approval_gate=_approving_gate,
    )
    res_approved = await runner_approved.run(task)
    assert res_approved.commit_sha == "abc1234"
    assert len(committed) == 1


@pytest.mark.asyncio
async def test_loop_approval_gate_with_direct_bridge_request_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove that passing bridge.request_approval directly as approval_gate works positionally."""
    repo = tmp_path / "repo2"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "file.txt").write_text("hello", encoding="utf-8")

    from coding_harness.contracts import BackendKind, HarnessRunResult

    committed = []

    async def _mock_get_changed_files(w: Path) -> list[str]:
        return ["file.txt"]

    async def _mock_get_diff(w: Path) -> tuple[str, bool]:
        return ("diff --git ...", False)

    async def _mock_commit_changes(w: Path, files: list[str], msg: str) -> dict[str, Any]:
        committed.append((files, msg))
        return {"ok": True, "commit_sha": "def5678"}

    monkeypatch.setattr("coding_harness.loop.get_changed_files", _mock_get_changed_files)
    monkeypatch.setattr("coding_harness.loop.get_diff", _mock_get_diff)
    monkeypatch.setattr("coding_harness.loop.commit_changes", _mock_commit_changes)

    class _DummyBackend:
        async def is_available(self) -> tuple[bool, str]:
            return (True, "ok")

        async def execute(self, task: Any, workdir: Any, **kwargs: Any) -> HarnessRunResult:
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                backend=BackendKind.NATIVE,
                iterations_used=1,
                changed_files=["file.txt"],
            )

    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db", default_ttl_secs=1.0)
    discord_sent: list[tuple[str, dict[str, Any]]] = []

    async def _discord(evt: str, payload: dict[str, Any]) -> None:
        discord_sent.append((evt, payload))

    bridge = HarnessHudBridge(registry=reg, is_hud_online=lambda: True, discord_notify=_discord)

    # 1. Deny path: auto-resolver denies
    async def _auto_resolver_deny() -> None:
        await asyncio.sleep(0.05)
        pending = reg.list_pending()
        if pending:
            reg.resolve(pending[0].token_id, approve=False, decided_by="gpui_hud")

    resolver_deny_task = asyncio.create_task(_auto_resolver_deny())
    runner = CodingHarnessRunner(
        backend_overrides={BackendKind.NATIVE: _DummyBackend()},
        approval_gate=bridge.request_approval,
    )
    events: list[HarnessEvent] = []
    task_deny = HarnessTask(
        task_id="t-bridge-deny",
        goal="Task to be denied",
        repo_path=str(repo),
        config=HarnessConfig(auto_commit=True, run_verifier=False, use_worktree=False),
    )
    res_denied = await runner.run(task_deny, on_event=events.append)
    await resolver_deny_task
    assert res_denied.status == JobStatus.COMPLETED
    assert res_denied.commit_sha is None
    assert committed == []
    assert any("Commit skipped: human approval denied or expired" in e.message for e in events)

    # 2. Approve path: auto-resolver approves
    async def _auto_resolver_approve() -> None:
        await asyncio.sleep(0.05)
        pending = reg.list_pending()
        if pending:
            reg.resolve(pending[0].token_id, approve=True, decided_by="gpui_hud")

    resolver_approve_task = asyncio.create_task(_auto_resolver_approve())
    task_approve = HarnessTask(
        task_id="t-bridge-approve",
        goal="Task to be approved",
        repo_path=str(repo),
        config=HarnessConfig(auto_commit=True, run_verifier=False, use_worktree=False),
    )
    res_approved = await runner.run(task_approve)
    await resolver_approve_task
    assert res_approved.status == JobStatus.COMPLETED
    assert res_approved.commit_sha == "def5678"
    assert len(committed) == 1


@pytest.mark.asyncio
async def test_request_approval_dynamic_hud_offline_transition(tmp_path: Path) -> None:
    """Exercising _watch_hud_stale where HUD starts online, then transitions to offline while pending."""
    sent: list[tuple[str, dict[str, Any]]] = []
    reg = HudApprovalRegistry(db_path=tmp_path / "approvals.db", default_ttl_secs=2.0)

    hud_online_flag = True

    def _is_online() -> bool:
        return hud_online_flag

    async def _discord(evt: str, payload: dict[str, Any]) -> None:
        sent.append((evt, payload))
        # Once discord receives fallback, simulate human approval via discord button
        reg.resolve(payload["token_id"], approve=True, decided_by="discord")

    bridge = HarnessHudBridge(registry=reg, is_hud_online=_is_online, discord_notify=_discord)

    async def _simulate_hud_drop() -> None:
        # HUD starts online, waits 0.6s (triggering watcher iteration), then drops offline
        await asyncio.sleep(0.6)
        nonlocal hud_online_flag
        hud_online_flag = False

    drop_task = asyncio.create_task(_simulate_hud_drop())
    approved = await bridge.request_approval(
        job_id="j-stale", action_type="git_auto_commit", summary="Stale HUD commit"
    )
    await drop_task

    assert approved is True
    assert len(sent) == 1
    assert sent[0][0] == "approval_fallback"
    assert sent[0][1]["job_id"] == "j-stale"
