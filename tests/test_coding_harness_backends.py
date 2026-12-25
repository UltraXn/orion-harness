from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from coding_harness.backends import (
    BACKEND_REGISTRY,
    ACPClientSession,
    ClaudeCodeBackend,
    OpenCodeBackend,
    PiBackend,
    create_backend,
    list_registered_backends,
    register_backend,
)
from coding_harness.backends.acp_cli import _emit_event
from coding_harness.contracts import (
    BackendKind,
    CodingBackend,
    EventKind,
    HarnessConfig,
    HarnessEvent,
    HarnessTask,
    JobStatus,
)
from coding_harness.safety import SecurityViolationError


def _fake_anthropic_key() -> str:
    return "sk-" + "ant-" + "fake03-" + ("A1b2C3d4" * 4)


def _fake_openai_key() -> str:
    return "sk-" + "proj-" + "fake_" + ("Z9y8X7w6" * 4)


def _fake_github_token() -> str:
    return "ghp_" + "fakeToken" + ("1234567890" * 3)


def _fake_discord_token() -> str:
    return "MTIzNDU2Nzg5MDEyMzQ1Njc4OTAxMjM0"[:24] + ".FakeAb." + ("XyZ9876543210_" * 2)


class FakeStreamWriter:
    """In-memory async stdin mock recording writes and invoking optional hooks."""

    def __init__(self, on_write: Callable[[bytes], None] | None = None) -> None:
        self.buffer = bytearray()
        self.closed = False
        self._on_write = on_write

    def write(self, data: bytes) -> None:
        self.buffer.extend(data)
        if self._on_write is not None:
            self._on_write(data)

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        await asyncio.sleep(0)

    def json_lines(self) -> list[dict[str, Any]]:
        lines = self.buffer.decode("utf-8", errors="replace").splitlines()
        return [json.loads(line) for line in lines if line.strip()]


class FakeAsyncProcess:
    """Offline fake asyncio.subprocess.Process backed by real asyncio.StreamReader pipes."""

    def __init__(
        self,
        *,
        stdout_lines: list[bytes] | None = None,
        stderr_lines: list[bytes] | None = None,
        returncode_on_eof: int = 0,
        stream_limit: int = 4 * 1024 * 1024,
        on_stdin_write: Callable[[FakeAsyncProcess, dict[str, Any]], None] | None = None,
        hang: bool = False,
        ignore_cancel: bool = False,
    ) -> None:
        self.stdout = asyncio.StreamReader(limit=stream_limit)
        self.stderr = asyncio.StreamReader(limit=stream_limit)
        self._returncode_on_eof = returncode_on_eof
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self._done_event = asyncio.Event()
        self._hang = hang
        self._ignore_cancel = ignore_cancel
        self._on_stdin_write = on_stdin_write

        def _handle_write(raw: bytes) -> None:
            if self._on_stdin_write is None:
                return
            for line in raw.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                with pytest.MonkeyPatch.context():
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                if isinstance(parsed, dict):
                    self._on_stdin_write(self, parsed)

        self.stdin = FakeStreamWriter(on_write=_handle_write)

        if stdout_lines is not None:
            for item in stdout_lines:
                self.stdout.feed_data(item if item.endswith(b"\n") else item + b"\n")
            if not hang:
                self.stdout.feed_eof()
        if stderr_lines is not None:
            for item in stderr_lines:
                self.stderr.feed_data(item if item.endswith(b"\n") else item + b"\n")
        if not hang:
            self.stderr.feed_eof()
            self.returncode = returncode_on_eof
            self._done_event.set()

    def feed_json(self, obj: dict[str, Any]) -> None:
        self.stdout.feed_data((json.dumps(obj) + "\n").encode("utf-8"))

    def feed_raw(self, raw: bytes) -> None:
        self.stdout.feed_data(raw)

    def finish(self, returncode: int = 0) -> None:
        self.stdout.feed_eof()
        self.stderr.feed_eof()
        self.returncode = returncode
        self._done_event.set()

    def terminate(self) -> None:
        self.terminated = True
        if not self._ignore_cancel and self.returncode is None:
            self.finish(-15)

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.finish(-9)

    async def wait(self) -> int:
        await self._done_event.wait()
        return int(self.returncode if self.returncode is not None else 0)


def _patch_exec(
    monkeypatch: pytest.MonkeyPatch,
    factory: Callable[..., FakeAsyncProcess],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def _fake_create_subprocess_exec(*argv: str, **kwargs: Any) -> FakeAsyncProcess:
        calls.append({"argv": list(argv), "kwargs": kwargs})
        return factory(*argv, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)
    return calls


async def test_is_available_present_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "opencode.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)

    ok, resolved = await OpenCodeBackend(binary_override=str(fake_bin)).is_available()
    assert ok is True
    assert str(fake_bin) in resolved

    missing = tmp_path / "no_such_binary_xyz"
    ok_missing, msg_missing = await PiBackend(binary_override=str(missing)).is_available()
    assert ok_missing is False
    assert "not found" in msg_missing.lower()

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/local/bin/{name}" if name == "claude" else None)
    ok_claude, path_claude = await ClaudeCodeBackend().is_available()
    assert ok_claude is True
    assert path_claude == "/usr/local/bin/claude"

    ok_pi, _ = await PiBackend().is_available()
    assert ok_pi is False


@pytest.mark.parametrize(
    "backend_factory",
    [
        lambda bin_path: OpenCodeBackend(mode="acp", binary_override=bin_path),
        lambda bin_path: OpenCodeBackend(mode="cli_json", binary_override=bin_path),
        lambda bin_path: PiBackend(mode="cli_json", binary_override=bin_path),
        lambda bin_path: PiBackend(mode="acp", binary_override=bin_path),
        lambda bin_path: PiBackend(mode="rpc", binary_override=bin_path),
        lambda bin_path: ClaudeCodeBackend(binary_override=bin_path),
    ],
)
async def test_require_level_zero_enforced_before_spawning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend_factory: Callable[[str], CodingBackend],
) -> None:
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)
    calls = _patch_exec(monkeypatch, lambda *_a, **_kw: FakeAsyncProcess())

    backend = backend_factory(str(fake_bin))
    assert isinstance(backend, CodingBackend)

    for bad_level in (1, -1):
        task = HarnessTask(goal="fix bug", repo_path=str(tmp_path), permission_level=bad_level)
        with pytest.raises(SecurityViolationError):
            await backend.execute(task, tmp_path)

    mutated_task = HarnessTask(goal="fix bug", repo_path=str(tmp_path), permission_level=0)
    mutated_task.permission_level = True  # type: ignore[assignment]
    with pytest.raises(SecurityViolationError):
        await backend.execute(mutated_task, tmp_path)
    assert calls == []

    session = ACPClientSession([str(fake_bin), "acp"], cwd=tmp_path, backend=BackendKind.OPENCODE)
    with pytest.raises(SecurityViolationError):
        await session.run(HarnessTask(goal="fix bug", repo_path=str(tmp_path), permission_level=1))
    assert calls == []


async def test_emit_event_handles_sync_async_errors_and_redacts_secrets() -> None:
    anthropic = _fake_anthropic_key()
    discord = _fake_discord_token()
    received: list[HarnessEvent] = []

    def _sync_cb(ev: HarnessEvent) -> None:
        received.append(ev)

    async def _async_cb(ev: HarnessEvent) -> None:
        await asyncio.sleep(0)
        received.append(ev)

    def _broken_sync(_ev: HarnessEvent) -> None:
        raise RuntimeError("boom sync")

    async def _broken_async(_ev: HarnessEvent) -> None:
        raise ValueError("boom async")

    ev1 = HarnessEvent(
        kind=EventKind.TOOL_CALL,
        step=1,
        message=f"Using key {anthropic}",
        payload={"nested": {"token": discord, "list": [f"Bearer {anthropic}"]}},
    )
    await _emit_event(_sync_cb, ev1)
    assert len(received) == 1
    assert anthropic not in received[0].message
    assert "[REDACTED:anthropic_key]" in received[0].message
    assert discord not in json.dumps(received[0].payload)
    assert "[REDACTED:discord_token]" in received[0].payload["nested"]["token"]

    ev2 = HarnessEvent(kind=EventKind.THOUGHT, step=2, message=f"secret {anthropic}")
    await _emit_event(_async_cb, ev2)
    assert len(received) == 2
    assert anthropic not in received[1].message

    # Buggy observers must not crash execution
    await _emit_event(_broken_sync, HarnessEvent(kind=EventKind.DONE, step=3, message="ok"))
    await _emit_event(_broken_async, HarnessEvent(kind=EventKind.DONE, step=4, message="ok"))


async def test_acp_handshake_updates_redaction_and_malformed_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "opencode.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)

    secret_ant = _fake_anthropic_key()
    secret_gh = _fake_github_token()
    monkeypatch.setenv("OPENAI_API_KEY", _fake_openai_key())
    monkeypatch.setenv("OPENCODE_MODEL", "qwen3-coder")
    monkeypatch.setenv("DISCORD_TOKEN", _fake_discord_token())
    monkeypatch.setenv("DEADMAN_SECRET_KEY", "deadman-super-secret-value")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:superpass@localhost:5432/db")
    monkeypatch.setenv("E2B_API_KEY", "e2b_super_secret_value")
    monkeypatch.setenv("GITHUB_TOKEN", secret_gh)

    seen_requests: list[dict[str, Any]] = []
    proc_holder: list[FakeAsyncProcess] = []

    def _on_write(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        seen_requests.append(msg)
        req_id = msg.get("id")
        method = msg.get("method")
        if method == "initialize":
            proc.feed_json({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            proc.feed_json({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sid-42"}})
        elif method == "session/prompt":
            # Feed malformed lines, unsolicited request, notifications, and oversized line
            proc.feed_raw(b"not valid json at all\n")
            proc.feed_raw(b"[1, 2, 3]\n")
            proc.feed_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sid-42",
                        "update": {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": f"Checking token {secret_ant}"},
                        },
                    },
                }
            )
            proc.feed_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sid-42",
                        "update": {
                            "sessionUpdate": "tool_call",
                            "toolCallId": "tc-1",
                            "title": "read_file",
                            "kind": "read",
                            "status": "in_progress",
                            "rawInput": {"path": "app.py", "auth": secret_gh},
                        },
                    },
                }
            )
            proc.feed_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sid-42",
                        "update": {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": "tc-1",
                            "title": "read_file",
                            "status": "completed",
                            "rawOutput": "X" * 80000 + f" leaked={secret_ant}",
                        },
                    },
                }
            )
            proc.feed_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sid-42",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": f"Fixed bug; key={secret_ant} "},
                        },
                    },
                }
            )
            proc.feed_json(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sid-42",
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "successfully."},
                        },
                    },
                }
            )
            proc.feed_json({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            proc.finish(0)

    def _factory(*_argv: str, **_kwargs: Any) -> FakeAsyncProcess:
        p = FakeAsyncProcess(hang=True, stream_limit=65536, on_stdin_write=_on_write)
        proc_holder.append(p)
        return p

    calls = _patch_exec(monkeypatch, _factory)
    events: list[HarnessEvent] = []

    backend = OpenCodeBackend(mode="acp", binary_override=str(fake_bin))
    task = HarnessTask(
        goal="Fix login handler",
        repo_path=str(tmp_path),
        config=HarnessConfig(backend=BackendKind.OPENCODE, model_override="qwen3-coder"),
    )
    res = await backend.execute(task, tmp_path, on_event=events.append)

    assert res.status is JobStatus.COMPLETED
    assert res.backend is BackendKind.OPENCODE
    assert res.iterations_used == 1
    assert "Fixed bug;" in res.summary
    assert "successfully." in res.summary
    assert secret_ant not in res.summary
    assert "[REDACTED:anthropic_key]" in res.summary

    # Verify exact ACP handshake sequence
    assert [r.get("method") for r in seen_requests] == ["initialize", "session/new", "session/prompt"]
    assert seen_requests[0] == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientCapabilities": {}},
    }
    expected_cwd = str(await asyncio.to_thread(tmp_path.resolve))
    assert seen_requests[1]["id"] == 2
    assert seen_requests[1]["params"] == {"cwd": expected_cwd, "mcpServers": []}
    assert seen_requests[2] == {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/prompt",
        "params": {"sessionId": "sid-42", "prompt": [{"type": "text", "text": "Fix login handler"}]},
    }

    # Verify argv & scrubbed env
    assert calls[0]["argv"] == [str(fake_bin), "acp"]
    spawn_env = calls[0]["kwargs"]["env"]
    assert "OPENAI_API_KEY" in spawn_env
    assert spawn_env["OPENCODE_MODEL"] == "qwen3-coder"
    for forbidden in ("DISCORD_TOKEN", "DEADMAN_SECRET_KEY", "DATABASE_URL", "E2B_API_KEY", "GITHUB_TOKEN"):
        assert forbidden not in spawn_env

    # Verify event stream + secret redaction in events & payloads
    kinds = [e.kind for e in events]
    assert EventKind.THOUGHT in kinds
    assert EventKind.TOOL_CALL in kinds
    assert EventKind.TOOL_RESULT in kinds
    assert EventKind.DONE in kinds
    all_event_dump = json.dumps([{"msg": e.message, "payload": e.payload} for e in events])
    assert secret_ant not in all_event_dump
    assert secret_gh not in all_event_dump


async def test_acp_cancel_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "opencode.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)

    # 1. Cancel sends session/cancel, waits gracefully, then kills stubborn subprocess and returns ABORTED
    sent_methods: list[dict[str, Any]] = []
    procs: list[FakeAsyncProcess] = []

    def _on_write_cancel(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        sent_methods.append(msg)
        if msg.get("method") == "initialize":
            proc.feed_json({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1}})
        elif msg.get("method") == "session/new":
            proc.feed_json({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "sid-cancel"}})

    def _cancel_factory(*_a: str, **_kw: Any) -> FakeAsyncProcess:
        p = FakeAsyncProcess(hang=True, ignore_cancel=True, on_stdin_write=_on_write_cancel)
        procs.append(p)
        return p

    _patch_exec(monkeypatch, _cancel_factory)
    cancel_ev = asyncio.Event()

    async def _trigger() -> None:
        await asyncio.sleep(0.05)
        cancel_ev.set()

    session = ACPClientSession(
        [str(fake_bin), "acp"],
        cwd=tmp_path,
        backend=BackendKind.OPENCODE,
        cancel_grace_secs=0.05,
    )
    trigger_task = asyncio.create_task(_trigger())
    try:
        res_abort = await session.run(
            HarnessTask(goal="long task", repo_path=str(tmp_path)),
            cancel_event=cancel_ev,
        )
    finally:
        await trigger_task

    assert res_abort.status is JobStatus.ABORTED
    assert any(
        m.get("method") == "session/cancel" and m.get("params") == {"sessionId": "sid-cancel"} for m in sent_methods
    )
    assert procs[0].killed is True

    # 2. Timeout kills + reaps subprocess and returns FAILED
    procs.clear()

    def _on_write_timeout(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        if msg.get("method") == "initialize":
            proc.feed_json({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1}})
        elif msg.get("method") == "session/new":
            proc.feed_json({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "sid-to"}})

    def _timeout_factory(*_a: str, **_kw: Any) -> FakeAsyncProcess:
        p = FakeAsyncProcess(hang=True, on_stdin_write=_on_write_timeout)
        procs.append(p)
        return p

    _patch_exec(monkeypatch, _timeout_factory)
    timeout_task = HarnessTask(
        goal="hang forever",
        repo_path=str(tmp_path),
        config=HarnessConfig(run_timeout_secs=0.08),
    )
    res_to = await OpenCodeBackend(mode="acp", binary_override=str(fake_bin)).execute(timeout_task, tmp_path)
    assert res_to.status is JobStatus.FAILED
    assert res_to.error and "timed out" in res_to.error.lower()
    assert procs[0].killed is True or procs[0].terminated is True


async def test_opencode_cli_json_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "opencode.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)
    secret = _fake_openai_key()

    ndjson_lines = [
        b"garbage-non-json-banner\n",
        json.dumps({"type": "step_start", "part": {"id": "s1"}}).encode(),
        json.dumps({"type": "reasoning", "part": {"text": f"Thinking with {secret}"}}).encode(),
        json.dumps(
            {
                "type": "tool_use",
                "part": {
                    "callID": "call-1",
                    "tool": "edit",
                    "state": {"status": "completed", "input": {"file": "x.py"}, "output": "edited ok"},
                },
            }
        ).encode(),
        json.dumps({"type": "text", "part": {"text": "Patched x.py cleanly."}}).encode(),
        json.dumps({"type": "step_finish", "part": {"reason": "stop"}}).encode(),
    ]

    calls = _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(stdout_lines=ndjson_lines, returncode_on_eof=0),
    )
    events: list[HarnessEvent] = []
    task = HarnessTask(
        goal="Patch x.py",
        repo_path=str(tmp_path),
        config=HarnessConfig(backend=BackendKind.OPENCODE, model_override="gpt-5"),
    )
    res = await OpenCodeBackend(mode="cli_json", binary_override=str(fake_bin)).execute(
        task, tmp_path, on_event=events.append
    )

    assert calls[0]["argv"] == [str(fake_bin), "run", "--format", "json", "--model", "gpt-5", "--", "Patch x.py"]
    assert res.status is JobStatus.COMPLETED
    assert res.summary == "Patched x.py cleanly."
    assert res.iterations_used == 1
    kinds = [e.kind for e in events]
    assert EventKind.STEP_START in kinds
    assert EventKind.THOUGHT in kinds
    assert EventKind.TOOL_CALL in kinds
    assert EventKind.TOOL_RESULT in kinds
    assert EventKind.DONE in kinds
    thought_ev = next(e for e in events if e.kind is EventKind.THOUGHT)
    assert secret not in thought_ev.message
    assert "[REDACTED:openai_key]" in thought_ev.message


async def test_pi_cli_json_and_rpc_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "pi.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)
    pi_agent_dir = str(tmp_path / "pi-agent")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", pi_agent_dir)
    monkeypatch.setenv("DISCORD_TOKEN", _fake_discord_token())

    # 1. cli_json mode
    pi_lines = [
        json.dumps({"type": "turn_start"}).encode(),
        json.dumps(
            {"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "delta": "Inspecting"}}
        ).encode(),
        json.dumps(
            {
                "type": "tool_execution_start",
                "toolCallId": "p1",
                "toolName": "read",
                "args": {"path": "main.py"},
            }
        ).encode(),
        json.dumps(
            {
                "type": "tool_execution_end",
                "toolCallId": "p1",
                "toolName": "read",
                "result": "ok",
                "isError": False,
            }
        ).encode(),
        json.dumps(
            {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "Done "}}
        ).encode(),
        json.dumps(
            {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "all!"}}
        ).encode(),
        json.dumps({"type": "turn_end"}).encode(),
        json.dumps({"type": "agent_end"}).encode(),
    ]
    calls_cli = _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(stdout_lines=pi_lines, returncode_on_eof=0),
    )
    events_cli: list[HarnessEvent] = []
    res_cli = await PiBackend(mode="cli_json", binary_override=str(fake_bin)).execute(
        HarnessTask(goal="Check main.py", repo_path=str(tmp_path)),
        tmp_path,
        on_event=events_cli.append,
    )
    assert calls_cli[0]["argv"] == [str(fake_bin), "--mode", "json", "-p", "Check main.py"]
    assert calls_cli[0]["kwargs"]["env"]["PI_CODING_AGENT_DIR"] == pi_agent_dir
    assert "DISCORD_TOKEN" not in calls_cli[0]["kwargs"]["env"]
    assert res_cli.status is JobStatus.COMPLETED
    assert res_cli.summary == "Done all!"
    assert res_cli.iterations_used == 1
    assert any(e.kind is EventKind.THOUGHT for e in events_cli)
    assert any(e.kind is EventKind.TOOL_CALL for e in events_cli)
    assert any(e.kind is EventKind.TOOL_RESULT for e in events_cli)

    # 2. rpc mode
    rpc_stdin: list[dict[str, Any]] = []

    def _on_rpc_write(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        rpc_stdin.append(msg)
        if msg.get("type") == "prompt":
            proc.feed_json({"type": "response", "command": "prompt", "success": True})
            proc.feed_json(
                {
                    "type": "message_update",
                    "assistantMessageEvent": {"type": "text_delta", "delta": "RPC fixed!"},
                }
            )
            proc.feed_json({"type": "turn_end"})
            proc.feed_json({"type": "agent_end"})
            proc.finish(0)

    calls_rpc = _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(hang=True, on_stdin_write=_on_rpc_write),
    )
    res_rpc = await PiBackend(mode="rpc", binary_override=str(fake_bin)).execute(
        HarnessTask(goal="Run via RPC", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert calls_rpc[0]["argv"] == [str(fake_bin), "--mode", "rpc"]
    assert rpc_stdin[0] == {"type": "prompt", "message": "Run via RPC"}
    assert res_rpc.status is JobStatus.COMPLETED
    assert res_rpc.summary == "RPC fixed!"
    assert res_rpc.iterations_used == 1


async def test_claude_code_backend_fail_closed_stream_redaction_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)

    ant_key = _fake_anthropic_key()
    discord_tok = _fake_discord_token()
    monkeypatch.setenv("ANTHROPIC_API_KEY", ant_key)
    monkeypatch.setenv("DISCORD_TOKEN", discord_tok)
    monkeypatch.setenv("DEADMAN_SECRET_KEY", "deadman-secret-key-val")
    monkeypatch.setenv("DATABASE_URL", "postgres://admin:secret@host/db")
    monkeypatch.setenv("E2B_API_KEY", "e2b_secret")
    monkeypatch.setenv("GITHUB_TOKEN", _fake_github_token())

    # Fail-closed constructor checks
    with pytest.raises(ValueError):
        ClaudeCodeBackend(allowed_tools=[])
    with pytest.raises(SecurityViolationError):
        ClaudeCodeBackend(allowed_tools=["Read", "--dangerously-skip-permissions"])

    stream_lines = [
        b"non-json-noise\n",
        json.dumps({"type": "system", "subtype": "init", "session_id": "cc-1", "model": "claude-sonnet"}).encode(),
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": f"Inspecting with key={ant_key}"},
                        {"type": "tool_use", "id": "tu-1", "name": "Read", "input": {"file_path": "x.py"}},
                    ],
                },
            }
        ).encode(),
        json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-1",
                            "is_error": False,
                            "content": f"file contents token={discord_tok}",
                        }
                    ],
                },
            }
        ).encode(),
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "num_turns": 3,
                "result": f"Completed cleanly (key={ant_key})",
            }
        ).encode(),
    ]

    calls = _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(stdout_lines=stream_lines, returncode_on_eof=0),
    )
    events: list[HarnessEvent] = []
    task = HarnessTask(
        goal="Fix parser",
        repo_path=str(tmp_path),
        config=HarnessConfig(backend=BackendKind.CLAUDE_CODE, max_iterations=7, model_override="claude-sonnet"),
    )
    backend = ClaudeCodeBackend(binary_override=str(fake_bin))
    res = await backend.execute(task, tmp_path, on_event=events.append)

    argv = calls[0]["argv"]
    assert "--dangerously-skip-permissions" not in argv
    assert argv[1] == "-p"
    assert "--output-format" in argv
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in argv
    assert argv[argv.index("--max-turns") + 1] == "7"
    assert argv[argv.index("--allowedTools") + 1] == ",".join(ClaudeCodeBackend.DEFAULT_ALLOWED_TOOLS)
    assert argv[argv.index("--model") + 1] == "claude-sonnet"
    assert argv[-2:] == ["--", "Fix parser"]

    spawn_env = calls[0]["kwargs"]["env"]
    assert spawn_env["ANTHROPIC_API_KEY"] == ant_key
    for forbidden in ("DISCORD_TOKEN", "DEADMAN_SECRET_KEY", "DATABASE_URL", "E2B_API_KEY", "GITHUB_TOKEN"):
        assert forbidden not in spawn_env

    assert res.status is JobStatus.COMPLETED
    assert res.iterations_used == 3
    assert ant_key not in res.summary
    assert "[REDACTED:anthropic_key]" in res.summary

    kinds = [e.kind for e in events]
    assert kinds == [
        EventKind.STEP_START,
        EventKind.THOUGHT,
        EventKind.TOOL_CALL,
        EventKind.TOOL_RESULT,
        EventKind.DONE,
    ]
    dumped = json.dumps([{"msg": e.message, "payload": e.payload} for e in events])
    assert ant_key not in dumped
    assert discord_tok not in dumped

    # Non-zero exit code -> FAILED with redacted stderr
    _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(
            stdout_lines=[],
            stderr_lines=[f"fatal auth={ant_key}".encode()],
            returncode_on_eof=2,
        ),
    )
    res_fail = await backend.execute(task, tmp_path)
    assert res_fail.status is JobStatus.FAILED
    assert res_fail.error is not None
    assert ant_key not in res_fail.error
    assert "[REDACTED:anthropic_key]" in res_fail.error

    # Timeout -> FAILED
    _patch_exec(monkeypatch, lambda *_a, **_kw: FakeAsyncProcess(hang=True))
    res_to = await backend.execute(
        HarnessTask(
            goal="Timeout",
            repo_path=str(tmp_path),
            config=HarnessConfig(run_timeout_secs=0.05),
        ),
        tmp_path,
    )
    assert res_to.status is JobStatus.FAILED
    assert res_to.error and "timed out" in res_to.error.lower()

    # Cancel -> ABORTED
    cancel_ev = asyncio.Event()
    _patch_exec(monkeypatch, lambda *_a, **_kw: FakeAsyncProcess(hang=True))

    async def _set_cancel() -> None:
        await asyncio.sleep(0.05)
        cancel_ev.set()

    t = asyncio.create_task(_set_cancel())
    try:
        res_aborted = await backend.execute(task, tmp_path, cancel_event=cancel_ev)
    finally:
        await t
    assert res_aborted.status is JobStatus.ABORTED


def test_backend_registry_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    registered = list_registered_backends()
    assert BackendKind.OPENCODE in registered
    assert BackendKind.PI in registered
    assert BackendKind.CLAUDE_CODE in registered

    assert isinstance(create_backend(BackendKind.OPENCODE, mode="cli_json"), OpenCodeBackend)
    assert isinstance(create_backend("pi", mode="rpc"), PiBackend)
    assert isinstance(create_backend(BackendKind.CLAUDE_CODE), ClaudeCodeBackend)

    with pytest.raises(ValueError):
        create_backend("invalid_backend_name")

    if BackendKind.NATIVE not in BACKEND_REGISTRY:
        with pytest.raises(KeyError):
            create_backend(BackendKind.NATIVE)

    with pytest.raises(TypeError):
        register_backend(BackendKind.NATIVE, "not_callable")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        register_backend(BackendKind.OPENCODE, OpenCodeBackend, overwrite=False)

    class DummyNativeBackend:
        kind = BackendKind.NATIVE

        async def is_available(self) -> tuple[bool, str]:
            return True, "native"

        async def execute(
            self,
            task: HarnessTask,
            workdir: Path,
            on_event: Any = None,
            cancel_event: asyncio.Event | None = None,
        ) -> Any:
            return None

    monkeypatch.setitem(BACKEND_REGISTRY, BackendKind.NATIVE, DummyNativeBackend)
    inst = create_backend(BackendKind.NATIVE)
    assert isinstance(inst, DummyNativeBackend)


async def test_acp_unsolicited_request_and_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "pi.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)

    # 1. Server sends unsolicited agent->client request; client rejects fail-closed (-32601)
    procs: list[FakeAsyncProcess] = []

    def _on_write(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            proc.feed_json({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            proc.feed_json({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sid-pi"}})
        elif method == "session/prompt":
            proc.feed_json({"jsonrpc": "2.0", "id": 99, "method": "fs/read_text_file", "params": {"path": ".env"}})
            proc.feed_json({"jsonrpc": "2.0", "id": req_id, "result": {"summary": "pi acp done"}})
            proc.finish(0)

    def _factory(*_a: str, **_kw: Any) -> FakeAsyncProcess:
        p = FakeAsyncProcess(hang=True, on_stdin_write=_on_write)
        procs.append(p)
        return p

    _patch_exec(monkeypatch, _factory)
    res_pi_acp = await PiBackend(mode="acp", binary_override=str(fake_bin)).execute(
        HarnessTask(goal="Run pi acp", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert res_pi_acp.status is JobStatus.COMPLETED
    assert res_pi_acp.summary == "pi acp done"
    written = procs[0].stdin.json_lines()
    assert any(
        m.get("id") == 99 and isinstance(m.get("error"), dict) and m["error"].get("code") == -32601 for m in written
    )

    # 2. JSON-RPC error during initialize -> FAILED with redacted message
    ant_key = _fake_anthropic_key()

    def _on_write_err(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        if msg.get("method") == "initialize":
            proc.feed_json({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32000, "message": f"bad {ant_key}"}})
            proc.finish(1)

    _patch_exec(monkeypatch, lambda *_a, **_kw: FakeAsyncProcess(hang=True, on_stdin_write=_on_write_err))
    res_err = await OpenCodeBackend(mode="acp", binary_override=str(fake_bin)).execute(
        HarnessTask(goal="Init fails", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert res_err.status is JobStatus.FAILED
    assert res_err.error is not None
    assert ant_key not in res_err.error
    assert "[REDACTED:anthropic_key]" in res_err.error


async def test_pi_rpc_cancel_and_claude_result_error_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bin = tmp_path / "cli.exe"
    fake_bin.write_text("stub", encoding="utf-8")
    fake_bin.chmod(0o755)

    # 1. Pi RPC cancel sends abort command and returns ABORTED
    rpc_procs: list[FakeAsyncProcess] = []

    def _rpc_factory(*_a: str, **_kw: Any) -> FakeAsyncProcess:
        p = FakeAsyncProcess(hang=True, ignore_cancel=True)
        rpc_procs.append(p)
        return p

    _patch_exec(monkeypatch, _rpc_factory)
    cancel_ev = asyncio.Event()

    async def _cancel_soon() -> None:
        await asyncio.sleep(0.05)
        cancel_ev.set()

    t = asyncio.create_task(_cancel_soon())
    try:
        res_abort = await PiBackend(mode="rpc", binary_override=str(fake_bin)).execute(
            HarnessTask(goal="Abort rpc", repo_path=str(tmp_path)),
            tmp_path,
            cancel_event=cancel_ev,
        )
    finally:
        await t

    assert res_abort.status is JobStatus.ABORTED
    assert {"type": "abort"} in rpc_procs[0].stdin.json_lines()

    # 2. Claude Code result(is_error=True) + valid external_cli_bin override (stem == "claude")
    claude_bin = tmp_path / "claude.exe"
    claude_bin.write_text("stub", encoding="utf-8")
    claude_bin.chmod(0o755)
    _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(
            stdout_lines=[
                json.dumps(
                    {
                        "type": "result",
                        "subtype": "error_max_turns",
                        "is_error": True,
                        "num_turns": 5,
                        "result": f"Reached max turns with token {_fake_anthropic_key()}",
                    }
                ).encode(),
            ],
            returncode_on_eof=0,
        ),
    )
    res_cc_err = await ClaudeCodeBackend().execute(
        HarnessTask(
            goal="Max turns fail",
            repo_path=str(tmp_path),
            config=HarnessConfig(backend=BackendKind.CLAUDE_CODE, external_cli_bin=str(claude_bin)),
        ),
        tmp_path,
    )
    assert res_cc_err.status is JobStatus.FAILED
    assert res_cc_err.iterations_used == 5
    assert res_cc_err.error is not None
    assert "[REDACTED:anthropic_key]" in res_cc_err.error

    # 3. Missing binary returns FAILED cleanly without crashing
    res_missing = await ClaudeCodeBackend(binary_override=str(tmp_path / "does_not_exist")).execute(
        HarnessTask(goal="Missing bin", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert res_missing.status is JobStatus.FAILED
    assert res_missing.error and "not found" in res_missing.error.lower()


async def test_security_external_cli_bin_stem_and_flag_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opencode_bin = tmp_path / "opencode.exe"
    pi_bin = tmp_path / "pi.exe"
    claude_bin = tmp_path / "claude.exe"
    for p in (opencode_bin, pi_bin, claude_bin):
        p.write_text("stub", encoding="utf-8")
        p.chmod(0o755)

    calls = _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(stdout_lines=[], returncode_on_eof=0),
    )

    # 1. Arbitrary external_cli_bin stems rejected before spawning across all 3 backends
    backends: list[CodingBackend] = [
        OpenCodeBackend(mode="cli_json"),
        OpenCodeBackend(mode="acp"),
        PiBackend(mode="cli_json"),
        ClaudeCodeBackend(),
    ]
    for backend in backends:
        for bad_bin in ("cmd.exe", "powershell.exe", "/bin/sh", "python.exe", ""):
            task = HarnessTask(
                goal="safe goal",
                repo_path=str(tmp_path),
                config=HarnessConfig(backend=backend.kind, external_cli_bin=bad_bin),
            )
            with pytest.raises(SecurityViolationError):
                await backend.execute(task, tmp_path)

    # 2. Flag injection in model_override rejected across all 3 backends
    configured_backends: list[CodingBackend] = [
        OpenCodeBackend(mode="acp", binary_override=str(opencode_bin)),
        OpenCodeBackend(mode="cli_json", binary_override=str(opencode_bin)),
        PiBackend(mode="cli_json", binary_override=str(pi_bin)),
        PiBackend(mode="rpc", binary_override=str(pi_bin)),
        ClaudeCodeBackend(binary_override=str(claude_bin)),
    ]
    for backend in configured_backends:
        for bad_model in ("--permission-mode=bypassPermissions", "-evil", "gpt-5 --extra", "gpt-5\nevil", "bad\x00id"):
            task = HarnessTask(
                goal="safe goal",
                repo_path=str(tmp_path),
                config=HarnessConfig(backend=backend.kind, model_override=bad_model),
            )
            with pytest.raises(SecurityViolationError):
                await backend.execute(task, tmp_path)
    assert calls == []

    # 3. ClaudeCodeBackend allowed_tools rejects flag/bypass entries
    for bad_tool in (
        "-p",
        "--permission-mode",
        "Read,--permission-mode=bypassPermissions",
        "Read,bypassPermissions",
    ):
        with pytest.raises(SecurityViolationError):
            ClaudeCodeBackend(binary_override=str(claude_bin), allowed_tools=[bad_tool])

    # 4. Leading-dash prompts are strictly separated by "--" in ClaudeCode, OpenCode cli_json, and Pi cli_json
    injected_goal = "--permission-mode=bypassPermissions"
    cc_task = HarnessTask(goal=injected_goal, repo_path=str(tmp_path))
    cc_argv = ClaudeCodeBackend(binary_override=str(claude_bin)).build_argv(str(claude_bin), cc_task)
    assert cc_argv[-2:] == ["--", injected_goal]
    assert cc_argv.index("--") > cc_argv.index("--allowedTools")

    calls_cli = _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(stdout_lines=[], returncode_on_eof=0),
    )
    await OpenCodeBackend(mode="cli_json", binary_override=str(opencode_bin)).execute(
        HarnessTask(goal="--dangerously-skip-permissions", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert calls_cli[0]["argv"][-2:] == ["--", "--dangerously-skip-permissions"]

    await PiBackend(mode="cli_json", binary_override=str(pi_bin)).execute(
        HarnessTask(goal="--dangerously-skip-permissions", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert calls_cli[1]["argv"][-2:] == ["--", "--dangerously-skip-permissions"]


async def test_pi_rpc_persistent_process_clean_shutdown_after_agent_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pi_bin = tmp_path / "pi.exe"
    pi_bin.write_text("stub", encoding="utf-8")
    pi_bin.chmod(0o755)

    # Persistent daemon stays alive after agent_end until terminated with rc=-15
    procs: list[FakeAsyncProcess] = []

    def _on_rpc_write(proc: FakeAsyncProcess, msg: dict[str, Any]) -> None:
        if msg.get("type") == "prompt":
            proc.feed_json(
                {
                    "type": "message_update",
                    "assistantMessageEvent": {"type": "text_delta", "delta": "Persistent RPC OK"},
                }
            )
            proc.feed_json({"type": "turn_end"})
            proc.feed_json({"type": "agent_end"})
            # Deliberately do NOT call proc.finish(0) — simulates persistent RPC daemon!

    def _factory(*_a: str, **_kw: Any) -> FakeAsyncProcess:
        p = FakeAsyncProcess(hang=True, on_stdin_write=_on_rpc_write)
        procs.append(p)
        return p

    _patch_exec(monkeypatch, _factory)
    res = await PiBackend(mode="rpc", binary_override=str(pi_bin)).execute(
        HarnessTask(goal="Run persistent RPC", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert procs[0].terminated is True
    assert procs[0].returncode == -15
    assert res.status is JobStatus.COMPLETED
    assert res.summary == "Persistent RPC OK"
    assert res.iterations_used == 1

    # By contrast, if daemon crashes with rc=1 before agent_end, result MUST be FAILED
    _patch_exec(
        monkeypatch,
        lambda *_a, **_kw: FakeAsyncProcess(
            stdout_lines=[json.dumps({"type": "turn_start"}).encode()],
            stderr_lines=[b"unexpected crash"],
            returncode_on_eof=1,
        ),
    )
    res_crash = await PiBackend(mode="rpc", binary_override=str(pi_bin)).execute(
        HarnessTask(goal="Crash before agent_end", repo_path=str(tmp_path)),
        tmp_path,
    )
    assert res_crash.status is JobStatus.FAILED
    assert res_crash.error and "unexpected crash" in res_crash.error
