from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

import coding_harness
from coding_harness import (
    BACKEND_REGISTRY,
    CODING_TOOLS_SCHEMA,
    BackendKind,
    CodingHarnessRunner,
    CodingHarnessWorker,
    CodingJobStore,
    EventCallback,
    EventKind,
    HarnessConfig,
    HarnessEvent,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
    NativeCodingBackend,
    SecurityViolationError,
    ToolCallRecord,
    build_initial_messages,
    compact_messages,
    create_backend,
    extract_thoughts,
    fingerprint_tool_calls,
    strip_split_markers,
)


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return res.stdout.strip()


def _init_repo(repo: Path, *, buggy_add: bool = True) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "harness-test@example.com")
    _git(repo, "config", "user.name", "Harness Tester")

    body = "    return a - b\n" if buggy_add else "    return a + b\n"
    (repo / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n.pytest_cache/\n.ruff_cache/\n.mypy_cache/\n",
        encoding="utf-8",
        newline="\n",
    )
    (repo / "app.py").write_text(
        f"def add(a: int, b: int) -> int:\n{body}",
        encoding="utf-8",
        newline="\n",
    )
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests" / "test_app.py").write_text(
        "from app import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
        newline="\n",
    )
    _git(repo, "add", ".gitignore", "app.py", "tests/test_app.py")
    _git(repo, "commit", "-m", "Initial commit")
    return repo.resolve()


class _ScriptedInference:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: int = 0
        self.recorded_tools: list[Any] = []
        self.recorded_providers: list[str | None] = []

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: float | None = None,
        forced_provider: str | None = None,
    ) -> dict[str, Any]:
        del temperature, max_tokens
        self.calls += 1
        self.recorded_tools.append(tools)
        self.recorded_providers.append(forced_provider)
        res = self._handler(self.calls, messages, tools)
        if asyncio.iscoroutine(res):
            return await res
        return res


def _tool_response(tool_calls: list[dict[str, Any]], content: str = "") -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                },
                "finish_reason": "tool_calls",
            }
        ]
    }


def _text_response(content: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ]
    }


def test_native_backend_registered_and_exported() -> None:
    assert BackendKind.NATIVE in BACKEND_REGISTRY
    backend = create_backend(BackendKind.NATIVE)
    assert isinstance(backend, NativeCodingBackend)
    assert coding_harness.CodingHarnessRunner is CodingHarnessRunner
    assert coding_harness.CodingHarnessWorker is CodingHarnessWorker
    assert coding_harness.CodingJobStore is CodingJobStore
    tool_names = [item["function"]["name"] for item in CODING_TOOLS_SCHEMA]
    assert tool_names == sorted(tool_names)


def test_context_budget_helpers_and_atomic_compaction(tmp_path: Path) -> None:
    raw = "<think>first idea</think>\nKeep me\n<SCRATCHPAD>\nsecond note\n</scratchpad>\n\n---SPLIT---\n\nEnd"
    stripped = strip_split_markers(raw)
    assert "---SPLIT---" not in stripped
    clean, thoughts = extract_thoughts(stripped)
    assert thoughts == ["first idea", "second note"]
    assert "Keep me" in clean and "End" in clean

    sig_a = fingerprint_tool_calls(
        [ToolCallRecord("1", "read_hashlines", {"rel_path": "a.py", "start_line": 1, "max_lines": 50})]
    )
    sig_b = fingerprint_tool_calls(
        [ToolCallRecord("2", "read_hashlines", {"max_lines": 50, "start_line": 1, "rel_path": "a.py"})]
    )
    assert sig_a == sig_b
    assert len(sig_a) == 16

    task = HarnessTask(goal="Fix add", repo_path=str(tmp_path), target_files=["app.py"])
    init_msgs = build_initial_messages(task, "repo")
    assert len(init_msgs) == 2
    assert init_msgs[0]["role"] == "system"
    assert "<task_goal>" in init_msgs[1]["content"]

    big_tool_output = "Z" * 2000
    msgs: list[dict[str, Any]] = [
        init_msgs[0],
        init_msgs[1],
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_hashlines", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_hashlines", "content": big_tool_output},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "list_files", "content": "ok-recent"},
    ]

    # Compaction phase 1 shrinks the older 2000-char tool output via truncate_head_tail(max_chars=600)
    # without dropping the turn or splitting assistant(tool_calls) from its tool response.
    compacted = compact_messages(msgs, max_chars=2600, keep_recent=2)
    assert compacted[0] == init_msgs[0]
    assert compacted[1] == init_msgs[1]
    c1_tool = next(m for m in compacted if m.get("tool_call_id") == "c1")
    assert len(c1_tool["content"]) <= 600
    assert "[truncated" in c1_tool["content"]

    # Tighter budget (below sys+task+c1_compacted+c2) drops complete older assistant+tool pair
    # atomically, never leaving orphan tool msgs.
    tight = compact_messages(msgs, max_chars=1250, keep_recent=2)
    tool_ids = [m["tool_call_id"] for m in tight if m.get("role") == "tool"]
    call_ids = [
        tc["id"] for m in tight if m.get("role") == "assistant" and m.get("tool_calls") for tc in m["tool_calls"]
    ]
    assert tool_ids == call_ids == ["c2"]


async def test_happy_path_end_to_end_worktree_and_auto_commit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=True)
    events: list[HarnessEvent] = []

    def _handler(step: int, messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        if step == 1:
            return _tool_response(
                [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_hashlines", "arguments": '{"rel_path": "app.py"}'},
                    }
                ]
            )
        if step == 2:
            last_tool = messages[-1]["content"]
            match = re.search(r"L2:([0-9a-fA-F]{3})\s*\|\s*return a - b", last_tool)
            assert match is not None, f"Unexpected hashline output: {last_tool}"
            line_hash = match.group(1)
            edit_args = json.dumps(
                {
                    "rel_path": "app.py",
                    "edits": [
                        {
                            "start_line": 2,
                            "start_hash": line_hash,
                            "new_content": "    return a + b",
                        }
                    ],
                }
            )
            return _tool_response(
                [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "edit_hashlines",
                            "arguments": edit_args,
                        },
                    }
                ]
            )
        if step == 3:
            return _tool_response(
                [
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": '{"command": ["pytest", "-q", "tests/test_app.py"]}',
                        },
                    }
                ]
            )
        return _tool_response(
            [
                {
                    "id": "call_4",
                    "type": "function",
                    "function": {"name": "finish_task", "arguments": '{"summary": "Fixed add() to sum a + b"}'},
                }
            ]
        )

    client = _ScriptedInference(_handler)
    runner = CodingHarnessRunner(inference_client=client)
    task = HarnessTask(
        goal="Fix add() in app.py",
        repo_path=str(repo),
        test_commands=[["pytest", "-q", "tests/test_app.py"]],
        config=HarnessConfig(
            backend=BackendKind.NATIVE,
            use_worktree=True,
            auto_commit=True,
            run_verifier=True,
            max_iterations=8,
        ),
    )

    result = await runner.run(task, on_event=events.append)
    assert result.status == JobStatus.COMPLETED
    assert result.verification is not None
    assert result.verification.passed is True
    assert result.changed_files == ["app.py"]
    assert result.commit_sha is not None and len(result.commit_sha) == 40
    assert result.worktree_path is not None
    assert result.branch_name is not None and result.branch_name.startswith("fix/auto-")
    assert _git(Path(result.worktree_path), "rev-parse", "HEAD") == result.commit_sha
    assert "return a - b" in (repo / "app.py").read_text(encoding="utf-8")
    assert "return a + b" in (Path(result.worktree_path) / "app.py").read_text(encoding="utf-8")
    assert any(ev.kind == EventKind.VERIFY_RESULT for ev in events)
    assert any(ev.kind == EventKind.DONE for ev in events)


async def test_self_correction_after_failing_test(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=True)
    events: list[HarnessEvent] = []

    def _handler(step: int, messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        if step == 1:
            return _tool_response(
                [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": '{"rel_path": "app.py", "content": "def add(a: int, b: int) -> int:\\n    return 0\\n", "overwrite": true}',
                        },
                    }
                ]
            )
        if step == 2:
            return _tool_response(
                [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "finish_task", "arguments": '{"summary": "Try 1"}'},
                    }
                ]
            )
        if step == 3:
            assert messages[-1]["role"] == "tool"
            assert "failed" in messages[-1]["content"].lower()
            return _tool_response(
                [
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": '{"rel_path": "app.py", "content": "def add(a: int, b: int) -> int:\\n    return a + b\\n", "overwrite": true}',
                        },
                    }
                ]
            )
        return _tool_response(
            [
                {
                    "id": "c4",
                    "type": "function",
                    "function": {"name": "finish_task", "arguments": '{"summary": "Fixed after test failure"}'},
                }
            ]
        )

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(_handler))
    task = HarnessTask(
        goal="Fix add() with self-correction",
        repo_path=str(repo),
        test_commands=[["pytest", "-q", "tests/test_app.py"]],
        config=HarnessConfig(use_worktree=True, run_verifier=True, auto_commit=False, max_iterations=6),
    )

    result = await runner.run(task, on_event=events.append)
    assert result.status == JobStatus.COMPLETED
    assert result.verification is not None and result.verification.passed is True
    verify_events = [ev for ev in events if ev.kind == EventKind.VERIFY_RESULT]
    assert [ev.payload["passed"] for ev in verify_events] == [False, True]


async def test_doom_loop_repeated_tool_signature(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    events: list[HarnessEvent] = []

    def _handler(step: int, _messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        args = '{"rel_path": "app.py", "start_line": 1}' if step != 2 else '{"start_line": 1, "rel_path": "app.py"}'
        return _tool_response(
            [{"id": f"c{step}", "type": "function", "function": {"name": "read_hashlines", "arguments": args}}]
        )

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(_handler))
    task = HarnessTask(
        goal="Inspect forever",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, max_doom_repeats=3, max_iterations=6),
    )

    result = await runner.run(task, on_event=events.append)
    assert result.status == JobStatus.DOOM_LOOP
    assert result.iterations_used == 3
    assert any(ev.kind == EventKind.ERROR for ev in events)


async def test_doom_loop_repeated_error_signature(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=True)

    def _handler(step: int, _messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        if step == 1:
            return _tool_response(
                [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "create_file",
                            "arguments": '{"rel_path": "app.py", "content": "def add(a: int, b: int) -> int:\\n    return 0\\n", "overwrite": true}',
                        },
                    }
                ]
            )
        return _tool_response(
            [
                {
                    "id": f"f{step}",
                    "type": "function",
                    "function": {"name": "finish_task", "arguments": '{"summary": "Still broken"}'},
                }
            ]
        )

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(_handler))
    task = HarnessTask(
        goal="Hit same error twice",
        repo_path=str(repo),
        test_commands=[["pytest", "-q", "tests/test_app.py"]],
        config=HarnessConfig(use_worktree=True, run_verifier=True, max_same_error_retries=2, max_iterations=6),
    )

    result = await runner.run(task)
    assert result.status == JobStatus.DOOM_LOOP
    assert result.verification is not None and result.verification.passed is False


async def test_final_iteration_tools_none_forces_synthesis(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")

    def _handler(step: int, _messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        if step == 1:
            assert tools is not None
            return _tool_response(
                [{"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]
            )
        assert tools is None
        return _text_response("Final synthesis complete")

    client = _ScriptedInference(_handler)
    runner = CodingHarnessRunner(inference_client=client)
    task = HarnessTask(
        goal="Summarize repo",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False, max_iterations=2),
    )

    result = await runner.run(task)
    assert result.status == JobStatus.COMPLETED
    assert result.summary == "Final synthesis complete"
    assert client.recorded_tools[0] == CODING_TOOLS_SCHEMA
    assert client.recorded_tools[1] is None


async def test_thought_extraction_and_split_stripping_in_loop(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    events: list[HarnessEvent] = []

    def _handler(_step: int, _messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        return _text_response("<think>checking logic</think>\n\nFirst block\n\n---SPLIT---\n\nSecond block")

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(_handler))
    task = HarnessTask(
        goal="Report findings",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False, max_iterations=2),
    )

    result = await runner.run(task, on_event=events.append)
    assert result.status == JobStatus.COMPLETED
    assert result.summary == "First block\nSecond block"
    assert "<think>" not in result.summary
    assert "---SPLIT---" not in result.summary
    thought_events = [ev for ev in events if ev.kind == EventKind.THOUGHT]
    assert len(thought_events) == 1
    assert thought_events[0].message == "checking logic"


async def test_cancel_event_aborts_native_loop(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")

    # Pre-set cancel_event
    preset_cancel = asyncio.Event()
    preset_cancel.set()
    client_zero = _ScriptedInference(lambda *_args: _text_response("should not run"))
    res_preset = await NativeCodingBackend(inference_client=client_zero).execute(
        HarnessTask(goal="Noop", repo_path=str(repo)),
        repo,
        cancel_event=preset_cancel,
    )
    assert res_preset.status == JobStatus.ABORTED
    assert client_zero.calls == 0

    # Mid-flight cancel_event during slow inference call
    mid_cancel = asyncio.Event()

    async def _slow_handler(_step: int, _messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return _text_response("late")

    async def _trigger_abort() -> None:
        await asyncio.sleep(0.05)
        mid_cancel.set()

    trigger_task = asyncio.create_task(_trigger_abort())
    res_mid = await NativeCodingBackend(inference_client=_ScriptedInference(_slow_handler)).execute(
        HarnessTask(goal="Slow task", repo_path=str(repo), config=HarnessConfig(run_timeout_secs=5.0)),
        repo,
        cancel_event=mid_cancel,
    )
    await trigger_task
    assert res_mid.status == JobStatus.ABORTED


async def test_permission_level_and_local_provider_rejected(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    store = CodingJobStore(tmp_path / "jobs.db")
    await store.initialize()

    try:
        with pytest.raises(ValueError):
            HarnessTask(goal="Blocked bool", repo_path=str(repo), permission_level=True)  # type: ignore[arg-type]

        mutated_bool_task = HarnessTask(goal="Blocked mutated bool", repo_path=str(repo), permission_level=0)
        mutated_bool_task.permission_level = True  # type: ignore[assignment]
        int_perm_task = HarnessTask(goal="Blocked", repo_path=str(repo), permission_level=1)

        for bad_task in (int_perm_task, mutated_bool_task):
            with pytest.raises(SecurityViolationError):
                await NativeCodingBackend(inference_client=_ScriptedInference(lambda *_: _text_response("no"))).execute(
                    bad_task, repo
                )
            with pytest.raises(SecurityViolationError):
                await CodingHarnessRunner().run(bad_task)
            worker = CodingHarnessWorker(store=store)
            with pytest.raises(SecurityViolationError):
                await worker.start_job(bad_task)

        local_task = HarnessTask(
            goal="Reject local",
            repo_path=str(repo),
            config=HarnessConfig(forced_provider="local", use_worktree=False),
        )
        client = _ScriptedInference(lambda *_: _text_response("no"))
        res_local = await NativeCodingBackend(inference_client=client).execute(local_task, repo)
        assert res_local.status == JobStatus.FAILED
        assert "local" in (res_local.error or "").lower()
        assert client.calls == 0
    finally:
        await store.close()


class _UnsafeExternalBackend:
    kind = BackendKind.OPENCODE

    async def is_available(self) -> tuple[bool, str]:
        return True, "fake opencode"

    async def execute(
        self,
        task: HarnessTask,
        workdir: Path,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        del on_event, cancel_event
        dynamic_call = "ev" + "al('1')"
        (workdir / "bad.py").write_text(f"result = {dynamic_call}\n", encoding="utf-8", newline="\n")
        return HarnessRunResult(
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            backend=self.kind,
            summary="Wrote bad.py",
            iterations_used=1,
        )


async def test_external_backend_judgment_day_blocks_eval_and_refuses_auto_commit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=False)
    runner = CodingHarnessRunner(backend_overrides={BackendKind.OPENCODE: _UnsafeExternalBackend()})
    task = HarnessTask(
        goal="Run external backend",
        repo_path=str(repo),
        config=HarnessConfig(
            backend=BackendKind.OPENCODE,
            use_worktree=True,
            run_verifier=True,
            auto_commit=True,
        ),
    )

    result = await runner.run(task)
    assert result.status == JobStatus.FAILED
    assert result.verification is not None
    assert result.verification.passed is False
    assert result.verification.judgment_day_verdict == "BLOCKED"
    assert result.commit_sha is None
    assert "bad.py" in result.changed_files


async def test_store_wal_redaction_and_worker_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "coding_harness.db"
    store = CodingJobStore(db_path)
    await store.initialize()

    # Verify WAL mode directly
    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    repo = _init_repo(tmp_path / "repo")
    secret_tok = "sk-ant-" + ("A1b2C3d4" * 4)

    # Verify secret redaction in checkpoints + interrupted job cleanup
    t_interrupted = HarnessTask(goal="Interrupted task", repo_path=str(repo))
    await store.create_job(t_interrupted)
    await store.append_checkpoint(
        t_interrupted.task_id,
        HarnessEvent(
            kind=EventKind.TOOL_RESULT,
            step=1,
            message=f"Leaked {secret_tok}",
            payload={"token": secret_tok},
        ),
    )
    cps = await store.get_checkpoints(t_interrupted.task_id)
    assert len(cps) == 1
    assert secret_tok not in cps[0]["message"]
    assert "[REDACTED:" in cps[0]["message"]
    assert secret_tok not in (cps[0]["payload_json"] or "")
    marked = await store.mark_interrupted_jobs_failed()
    assert marked == 1
    interrupted_row = await store.get_job(t_interrupted.task_id)
    assert interrupted_row is not None and interrupted_row["status"] == JobStatus.FAILED.value

    # Worker background lifecycle: fast completion + notify_fn
    notifications: list[tuple[str, dict[str, Any]]] = []
    fast_client = _ScriptedInference(lambda *_: _text_response("Worker finished cleanly"))
    runner = CodingHarnessRunner(inference_client=fast_client)
    worker = CodingHarnessWorker(
        store=store,
        runner=runner,
        notify_fn=lambda name, payload: notifications.append((name, payload)),
    )
    await worker.initialize()

    t_fast = HarnessTask(
        goal="Quick worker job",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False),
    )
    job_id = await worker.start_job(t_fast)
    res_fast = await worker.wait_job(job_id, timeout=5.0)
    assert res_fast is not None and res_fast.status == JobStatus.COMPLETED

    status_fast = await worker.get_status(job_id)
    assert status_fast is not None
    assert status_fast["status"] == JobStatus.COMPLETED.value
    assert status_fast["is_active"] is False
    assert len(status_fast["checkpoints"]) >= 2
    assert any(name == "job_finished" and pl["status"] == "completed" for name, pl in notifications)

    # Worker background abort lifecycle
    async def _blocking_handler(*_args: Any) -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return _text_response("never")

    slow_worker = CodingHarnessWorker(
        store=store,
        runner=CodingHarnessRunner(inference_client=_ScriptedInference(_blocking_handler)),
    )
    t_slow = HarnessTask(
        goal="Slow abortable job",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False, run_timeout_secs=5.0),
    )
    slow_id = await slow_worker.start_job(t_slow)
    await asyncio.sleep(0.05)
    active_status = await slow_worker.get_status(slow_id)
    assert active_status is not None and active_status["is_active"] is True
    assert await slow_worker.request_abort(slow_id) is True

    res_slow = await slow_worker.wait_job(slow_id, timeout=5.0)
    assert res_slow is not None and res_slow.status == JobStatus.ABORTED
    final_slow_status = await slow_worker.get_status(slow_id)
    assert final_slow_status is not None and final_slow_status["status"] == JobStatus.ABORTED.value
    assert final_slow_status["is_active"] is False

    jobs = await slow_worker.list_jobs(limit=10)
    assert len(jobs) == 3

    await slow_worker.close()

    def _wal_size(path: Path) -> int | None:
        return path.stat().st_size if path.exists() else None

    wal_size = await asyncio.to_thread(_wal_size, Path(f"{db_path}-wal"))
    if wal_size is not None:
        assert wal_size == 0


async def test_parallel_read_only_tools_and_malformed_json_recovery(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=False)
    events: list[HarnessEvent] = []

    def _handler(step: int, messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        if step == 1:
            return _tool_response(
                [
                    {"id": "ro1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
                    {
                        "id": "ro2",
                        "type": "function",
                        "function": {"name": "read_hashlines", "arguments": '{"rel_path": "app.py"}'},
                    },
                    {"id": "ro3", "type": "function", "function": {"name": "git_status", "arguments": "{}"}},
                ]
            )
        if step == 2:
            # Verify all 3 parallel tool responses were appended in order
            assert [m["tool_call_id"] for m in messages[-3:]] == ["ro1", "ro2", "ro3"]
            return _tool_response(
                [{"id": "bad_json", "type": "function", "function": {"name": "read_hashlines", "arguments": "{broken"}}]
            )
        assert messages[-1]["role"] == "tool"
        assert "Invalid JSON arguments" in messages[-1]["content"]
        return _text_response("Recovered cleanly from malformed tool JSON")

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(_handler))
    task = HarnessTask(
        goal="Inspect and recover",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False, max_iterations=4),
    )
    result = await runner.run(task, on_event=events.append)
    assert result.status == JobStatus.COMPLETED
    assert "Recovered cleanly" in result.summary


async def test_run_tests_uses_cmd_timeout_over_tool_timeout(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=False)

    def _write_slow_test() -> None:
        (repo / "tests" / "test_slow.py").write_text(
            "import time\n\n\ndef test_slow_step() -> None:\n    time.sleep(0.25)\n    assert True\n",
            encoding="utf-8",
            newline="\n",
        )

    await asyncio.to_thread(_write_slow_test)

    def _handler(step: int, messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        if step == 1:
            return _tool_response(
                [
                    {
                        "id": "rt1",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": '{"command": ["pytest", "-q", "tests/test_slow.py"]}',
                        },
                    }
                ]
            )
        tool_payload = json.loads(messages[-1]["content"])
        assert tool_payload["ok"] is True
        assert tool_payload["returncode"] == 0
        return _text_response("Slow test succeeded under cmd_timeout_secs")

    runner = CodingHarnessRunner(inference_client=_ScriptedInference(_handler))
    task = HarnessTask(
        goal="Run test exceeding tool_timeout_secs but within cmd_timeout_secs",
        repo_path=str(repo),
        config=HarnessConfig(
            use_worktree=False,
            run_verifier=False,
            tool_timeout_secs=0.1,
            cmd_timeout_secs=5.0,
            run_timeout_secs=10.0,
            max_iterations=3,
        ),
    )

    result = await runner.run(task)
    assert result.status == JobStatus.COMPLETED
    assert "cmd_timeout_secs" in result.summary


async def test_missing_choices_surfaces_provider_error(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=False)
    events: list[HarnessEvent] = []
    secret_tok = "sk-ant-" + ("A1b2C3d4" * 4)

    class _ErrorPayloadInference:
        async def chat_completion(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"error": {"message": f"Upstream quota exceeded ({secret_tok})", "code": 429}}

    runner = CodingHarnessRunner(inference_client=_ErrorPayloadInference())
    task = HarnessTask(
        goal="Surface provider error",
        repo_path=str(repo),
        config=HarnessConfig(use_worktree=False, run_verifier=False),
    )

    result = await runner.run(task, on_event=events.append)
    assert result.status == JobStatus.FAILED
    assert result.error is not None
    assert "Upstream quota exceeded" in result.error
    assert secret_tok not in result.error
    assert any(ev.kind == EventKind.ERROR and "Upstream quota exceeded" in ev.message for ev in events)


async def test_runner_excludes_ephemeral_cache_paths(tmp_path: Path) -> None:
    repo = tmp_path / "bare_repo"

    def _init_bare_repo() -> Path:
        repo.mkdir(parents=True, exist_ok=True)
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.email", "harness-test@example.com")
        _git(repo, "config", "user.name", "Harness Tester")
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
        _git(repo, "add", "app.py")
        _git(repo, "commit", "-m", "Initial commit without gitignore")
        return repo.resolve()

    repo_resolved = await asyncio.to_thread(_init_bare_repo)

    class _CachePollutingBackend:
        kind = BackendKind.OPENCODE

        async def is_available(self) -> tuple[bool, str]:
            return True, "fake cache polluting backend"

        async def execute(
            self,
            task: HarnessTask,
            workdir: Path,
            on_event: EventCallback | None = None,
            cancel_event: asyncio.Event | None = None,
        ) -> HarnessRunResult:
            del on_event, cancel_event

            def _write_files() -> None:
                (workdir / "app.py").write_text("VALUE = 2\n", encoding="utf-8", newline="\n")
                (workdir / "__pycache__").mkdir(exist_ok=True)
                (workdir / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\x00pyc")
                (workdir / ".pytest_cache").mkdir(exist_ok=True)
                (workdir / ".pytest_cache" / "README.md").write_text("cache\n", encoding="utf-8", newline="\n")
                (workdir / ".ruff_cache").mkdir(exist_ok=True)
                (workdir / ".ruff_cache" / "state.json").write_text("{}\n", encoding="utf-8", newline="\n")
                (workdir / ".mypy_cache").mkdir(exist_ok=True)
                (workdir / ".mypy_cache" / "meta.json").write_text("{}\n", encoding="utf-8", newline="\n")
                (workdir / "scratch.pyo").write_bytes(b"\x00pyo")

            await asyncio.to_thread(_write_files)
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                backend=self.kind,
                summary="Updated app.py",
                iterations_used=1,
            )

    runner = CodingHarnessRunner(backend_overrides={BackendKind.OPENCODE: _CachePollutingBackend()})
    task = HarnessTask(
        goal="Filter ephemeral cache artifacts",
        repo_path=str(repo_resolved),
        config=HarnessConfig(
            backend=BackendKind.OPENCODE,
            use_worktree=True,
            run_verifier=False,
            auto_commit=True,
        ),
    )

    result = await runner.run(task)
    assert result.status == JobStatus.COMPLETED
    assert result.changed_files == ["app.py"]
    assert result.commit_sha is not None and result.worktree_path is not None
    committed_files = _git(
        Path(result.worktree_path), "show", "--pretty=", "--name-only", result.commit_sha
    ).splitlines()
    assert committed_files == ["app.py"]


async def test_worker_immediate_abort_before_run_job_never_reverts_to_running(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo", buggy_add=False)
    store = CodingJobStore(tmp_path / "race.db")
    await store.initialize()

    observed_statuses: list[str] = []
    orig_update = store.update_job

    async def _tracking_update(job_id: str, **kwargs: Any) -> None:
        if "status" in kwargs:
            st = kwargs["status"]
            observed_statuses.append(st.value if isinstance(st, JobStatus) else str(st))
        await orig_update(job_id, **kwargs)

    store.update_job = _tracking_update  # type: ignore[method-assign]
    notifications: list[str] = []
    worker = CodingHarnessWorker(
        store=store,
        runner=CodingHarnessRunner(inference_client=_ScriptedInference(lambda *_: _text_response("should not run"))),
        notify_fn=lambda name, _payload: notifications.append(name),
    )

    try:
        task = HarnessTask(
            goal="Abort immediately after start_job",
            repo_path=str(repo),
            config=HarnessConfig(use_worktree=False, run_verifier=False),
        )
        job_id = await worker.start_job(task)
        aborted = await worker.request_abort(job_id)
        assert aborted is True

        res = await worker.wait_job(job_id, timeout=5.0)
        assert res is not None
        assert res.status == JobStatus.ABORTED
        assert JobStatus.RUNNING.value not in observed_statuses
        assert "job_running" not in notifications
        persisted = await store.get_job(job_id)
        assert persisted is not None and persisted["status"] == JobStatus.ABORTED.value
        assert job_id not in worker._abort_requested

        # Verify bounded _results cache never exceeds 100 entries
        for idx in range(105):
            worker._store_result(
                f"job-{idx}",
                HarnessRunResult(task_id=f"job-{idx}", status=JobStatus.COMPLETED, backend=BackendKind.NATIVE),
            )
        assert len(worker._results) == 100
        assert "job-0" not in worker._results
        assert "job-104" in worker._results
    finally:
        await worker.close()
