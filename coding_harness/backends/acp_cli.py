from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from coding_harness.contracts import (
    BackendKind,
    EventCallback,
    EventKind,
    HarnessEvent,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
)
from coding_harness.safety import (
    SecurityViolationError,
    redact_secrets,
    require_level_zero,
    scrub_env,
    truncate_head_tail,
)

logger = logging.getLogger(__name__)

DEFAULT_STREAM_LIMIT: int = 4 * 1024 * 1024

_COMMON_LLM_XDG_ENV_ALLOW: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
)

OPENCODE_ENV_ALLOW: tuple[str, ...] = (
    *_COMMON_LLM_XDG_ENV_ALLOW,
    "OPENCODE_CONFIG",
    "OPENCODE_MODEL",
)

PI_ENV_ALLOW: tuple[str, ...] = (
    *_COMMON_LLM_XDG_ENV_ALLOW,
    "PI_CODING_AGENT_DIR",
)

_NEVER_ALLOW_ENV_EXACT: frozenset[str] = frozenset(
    {
        "DATABASE_URL",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    }
)

_NEVER_ALLOW_ENV_PREFIXES: tuple[str, ...] = (
    "DISCORD_",
    "DEADMAN_",
    "E2B_",
)


def _merge_env_allow(base_allow: Sequence[str], extra_env_allow: Iterable[str]) -> tuple[str, ...]:
    merged: list[str] = list(base_allow)
    seen = {item.upper() for item in merged}
    for raw_name in extra_env_allow:
        name = str(raw_name).strip()
        if not name:
            continue
        upper = name.upper()
        if upper in _NEVER_ALLOW_ENV_EXACT or upper.startswith(_NEVER_ALLOW_ENV_PREFIXES):
            continue
        if upper not in seen:
            seen.add(upper)
            merged.append(name)
    return tuple(merged)


def _redact_value(value: Any, *, _depth: int = 0) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if _depth >= 8:
        if isinstance(value, dict | list | tuple):
            return redact_secrets(str(value))
        return value
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else k): _redact_value(v, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, _depth=_depth + 1) for item in value)
    return value


async def _emit_event(on_event: EventCallback | None, event: HarnessEvent) -> bool:
    """Redact secrets on event message/payload and invoke sync or async observer safely."""
    event.message = redact_secrets(event.message)
    if event.payload:
        redacted_payload = _redact_value(event.payload)
        if isinstance(redacted_payload, dict):
            event.payload = redacted_payload
    if on_event is None:
        return True
    try:
        maybe_awaitable = on_event(event)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
    except Exception as exc:
        logger.debug("Observer callback failed on %s event: %s", event.kind.value, exc)
    return True


def _normalize_stem(executable: str) -> str:
    name = Path(executable.strip()).name.lower()
    for ext in (".exe", ".cmd", ".bat"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def _validate_external_cli_bin(external_cli_bin: str | None, *, expected_stem: str) -> str | None:
    """Validate untrusted task.config.external_cli_bin matches the backend's expected executable stem."""
    if external_cli_bin is None:
        return None
    if not isinstance(external_cli_bin, str) or not external_cli_bin.strip() or "\x00" in external_cli_bin:
        raise SecurityViolationError("task.config.external_cli_bin must be a non-empty string without NUL bytes")
    stem = _normalize_stem(external_cli_bin)
    if stem != expected_stem:
        raise SecurityViolationError(
            f"Untrusted task.config.external_cli_bin stem {stem!r} does not match expected {expected_stem!r}"
        )
    return external_cli_bin.strip()


def _validate_model_override(model_override: str | None) -> str | None:
    """Validate task.config.model_override against CLI flag injection, whitespace, and control chars."""
    if model_override is None:
        return None
    if not isinstance(model_override, str):
        raise SecurityViolationError("task.config.model_override must be a string")
    if not model_override or model_override != model_override.strip():
        raise SecurityViolationError("task.config.model_override cannot be empty or have surrounding whitespace")
    if model_override.startswith("-"):
        raise SecurityViolationError(f"Blocked CLI flag injection in model_override: {model_override!r}")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in model_override):
        raise SecurityViolationError("task.config.model_override cannot contain whitespace, NUL, or control chars")
    return model_override


def _resolve_binary(default_name: str, binary_override: str | None) -> tuple[bool, str]:
    target = binary_override.strip() if binary_override is not None else default_name
    if not target:
        return False, f"{default_name} binary path is empty"
    if "\x00" in target:
        raise SecurityViolationError(f"{default_name} binary path contains NUL byte")
    found = shutil.which(target)
    if found:
        return True, found
    if binary_override is not None:
        candidate = Path(target)
        if candidate.is_file():
            if os.name == "nt" or os.access(candidate, os.X_OK):
                return True, str(candidate)
            return False, f"Binary is not executable: {candidate}"
    return False, f"Binary {target!r} not found in PATH"


def _select_and_resolve_binary(
    *,
    default_name: str,
    binary_override: str | None,
    external_cli_bin: str | None,
) -> tuple[bool, str]:
    validated_ext = _validate_external_cli_bin(external_cli_bin, expected_stem=default_name)
    if binary_override is not None:
        if not isinstance(binary_override, str) or not binary_override.strip() or "\x00" in binary_override:
            raise SecurityViolationError("binary_override must be a non-empty string without NUL bytes")
    effective_override = binary_override if binary_override is not None else validated_ext
    return _resolve_binary(default_name, effective_override)


def _resolve_workdir(workdir: str | Path) -> Path:
    raw = str(workdir)
    if not raw.strip() or "\x00" in raw:
        raise SecurityViolationError("Working directory path cannot be empty or contain NUL bytes")
    return Path(raw).resolve()


def _validate_argv(argv: Sequence[str]) -> list[str]:
    if not argv:
        raise ValueError("Subprocess argv cannot be empty")
    cleaned: list[str] = []
    for idx, arg in enumerate(argv):
        if not isinstance(arg, str) or "\x00" in arg:
            raise SecurityViolationError(f"Invalid subprocess argv[{idx}]")
        cleaned.append(arg)
    if not cleaned[0].strip():
        raise SecurityViolationError("Subprocess binary cannot be empty")
    return cleaned


def _build_task_prompt(task: HarnessTask) -> str:
    parts = [task.goal]
    if task.target_files:
        parts.append("Target files:\n" + "\n".join(f"- {item}" for item in task.target_files))
    if task.test_commands:
        parts.append("Verification commands:\n" + "\n".join(f"- {' '.join(cmd)}" for cmd in task.test_commands))
    return "\n\n".join(parts)


async def _read_line_resilient(stream: Any, chunk_size: int = 65536) -> bytes:
    """Read one line from an async stream without clearing buffered data on LimitOverrunError."""
    if not hasattr(stream, "readuntil"):
        return await stream.readline()

    chunks: list[bytes] = []
    while True:
        try:
            part = await stream.readuntil(b"\n")
            chunks.append(part)
            break
        except asyncio.IncompleteReadError as exc:
            if exc.partial:
                chunks.append(exc.partial)
            break
        except asyncio.LimitOverrunError as exc:
            if exc.consumed > 0:
                chunks.append(await stream.readexactly(exc.consumed))
            else:
                chunk = await stream.read(chunk_size)
                if not chunk:
                    break
                chunks.append(chunk)
    return b"".join(chunks)


async def _drain_stderr(stream: Any, max_chars: int = 8192) -> str:
    if stream is None:
        return ""
    chunks: list[str] = []
    total_len = 0
    while True:
        raw = await _read_line_resilient(stream)
        if not raw:
            break
        text = raw.decode("utf-8", errors="replace")
        chunks.append(text)
        total_len += len(text)
        if total_len > max_chars * 2:
            combined, _ = truncate_head_tail("".join(chunks), max_chars=max_chars)
            chunks = [combined]
            total_len = len(combined)
    combined_final, _ = truncate_head_tail("".join(chunks), max_chars=max_chars)
    return redact_secrets(combined_final.strip())


async def _close_stdin(proc: Any) -> None:
    stdin = getattr(proc, "stdin", None)
    if stdin is None:
        return
    with contextlib.suppress(Exception):
        stdin.close()
    wait_closed = getattr(stdin, "wait_closed", None)
    if callable(wait_closed):
        with contextlib.suppress(Exception):
            await wait_closed()


async def _terminate_process(proc: Any, *, grace_secs: float = 1.0) -> int:
    if getattr(proc, "returncode", None) is None:
        term_fn = getattr(proc, "terminate", None)
        if callable(term_fn):
            with contextlib.suppress(ProcessLookupError, OSError):
                term_fn()
            try:
                await asyncio.wait_for(proc.wait(), timeout=grace_secs)
            except asyncio.TimeoutError:
                pass
        if getattr(proc, "returncode", None) is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
    rc = getattr(proc, "returncode", None)
    return int(rc) if rc is not None else -1


async def _write_json_line(proc: Any, payload: Mapping[str, Any]) -> None:
    stdin = getattr(proc, "stdin", None)
    if stdin is None:
        raise BrokenPipeError("Subprocess stdin is not available")
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    stdin.write(raw)
    drain = getattr(stdin, "drain", None)
    if callable(drain):
        await drain()


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _extract_any_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [_extract_any_text(item) for item in value]
        return "".join(part for part in parts if part)
    if isinstance(value, dict):
        for key in ("text", "delta", "thinking", "output", "message", "summary", "result"):
            val = value.get(key)
            if isinstance(val, str):
                return val
        content = value.get("content")
        if content is not None:
            return _extract_any_text(content)
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _format_jsonrpc_error(error_obj: Any) -> str:
    if isinstance(error_obj, dict):
        code = error_obj.get("code")
        msg = error_obj.get("message") or "Unknown JSON-RPC error"
        if code is not None:
            return f"JSON-RPC error ({code}): {msg}"
        return f"JSON-RPC error: {msg}"
    return f"JSON-RPC error: {error_obj}"


class ACPClientSession:
    """Async JSON-RPC 2.0 Agent Client Protocol (ACP) client over stdio subprocess pipes."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        backend: BackendKind,
        env_allow: Iterable[str] = (),
        env_extra: Mapping[str, str] | None = None,
        stream_limit: int = DEFAULT_STREAM_LIMIT,
        cancel_grace_secs: float = 2.0,
    ) -> None:
        self.argv = _validate_argv(argv)
        self.cwd = Path(cwd)
        self.backend = backend
        self.env_allow = tuple(env_allow)
        self.env_extra = dict(env_extra) if env_extra else None
        self.stream_limit = stream_limit
        self.cancel_grace_secs = cancel_grace_secs

    async def _read_next_jsonrpc(self, stdout: Any) -> dict[str, Any] | None:
        while True:
            raw = await _read_line_resilient(stdout)
            if not raw:
                return None
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                logger.debug("Ignoring malformed non-JSON line from ACP stdout: %s", redact_secrets(line[:200]))
                continue
            if not isinstance(parsed, dict):
                logger.debug("Ignoring non-object JSON line from ACP stdout")
                continue
            return parsed

    async def _handle_acp_notification(
        self,
        msg: dict[str, Any],
        *,
        on_event: EventCallback | None,
        summary_chunks: list[str],
        state: dict[str, int],
    ) -> None:
        method = msg.get("method")
        if method != "session/update":
            return
        params = msg.get("params")
        if not isinstance(params, dict):
            return
        raw_update = params.get("update")
        update = raw_update if isinstance(raw_update, dict) else params
        update_kind = str(update.get("sessionUpdate") or update.get("type") or "")

        if update_kind == "agent_message_chunk":
            chunk = _extract_any_text(update.get("content") if "content" in update else update)
            if chunk:
                summary_chunks.append(chunk)
            return

        if update_kind == "agent_thought_chunk":
            thought = _extract_any_text(update.get("content") if "content" in update else update)
            if thought:
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.THOUGHT,
                        step=state["step"],
                        message=thought,
                        payload={"session_update": "agent_thought_chunk"},
                    ),
                )
            return

        if update_kind == "tool_call":
            state["step"] += 1
            state["tool_calls"] += 1
            tool_name = str(
                update.get("title") or update.get("name") or update.get("toolName") or update.get("kind") or "tool"
            )
            tool_call_id = str(update.get("toolCallId") or update.get("id") or "")
            raw_input = update.get("rawInput")
            if raw_input is None:
                raw_input = update.get("input", update.get("arguments"))
            state["events"] += 1
            await _emit_event(
                on_event,
                HarnessEvent(
                    kind=EventKind.TOOL_CALL,
                    step=state["step"],
                    message=tool_name,
                    payload={
                        "tool_call_id": tool_call_id,
                        "name": tool_name,
                        "kind": update.get("kind"),
                        "status": update.get("status"),
                        "raw_input": raw_input,
                    },
                ),
            )
            return

        if update_kind == "tool_call_update":
            tool_call_id = str(update.get("toolCallId") or update.get("id") or "")
            status = str(update.get("status") or "")
            tool_name = str(update.get("title") or update.get("name") or update.get("toolName") or "")
            raw_output = update.get("rawOutput")
            if raw_output is None:
                raw_output = update.get("output", update.get("result", update.get("content")))
            output_text = _extract_any_text(raw_output)
            display_msg = output_text or (f"{tool_name}: {status}" if tool_name else status or "tool_call_update")
            state["events"] += 1
            await _emit_event(
                on_event,
                HarnessEvent(
                    kind=EventKind.TOOL_RESULT,
                    step=state["step"],
                    message=display_msg,
                    payload={
                        "tool_call_id": tool_call_id,
                        "name": tool_name,
                        "status": status,
                        "output": output_text,
                    },
                ),
            )

    async def _await_jsonrpc_response(
        self,
        proc: Any,
        *,
        expected_id: int,
        deadline: float,
        cancel_event: asyncio.Event | None,
        on_event: EventCallback | None,
        summary_chunks: list[str],
        state: dict[str, int],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Wait for response expected_id, returning (msg, abort_or_timeout_reason)."""
        loop = asyncio.get_running_loop()
        stdout = proc.stdout
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None, "cancelled"

            remaining = deadline - loop.time()
            if remaining <= 0:
                return None, "timeout"

            read_task: asyncio.Task[dict[str, Any] | None] = asyncio.create_task(self._read_next_jsonrpc(stdout))
            cancel_task: asyncio.Task[bool] | None = (
                asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
            )
            wait_set: set[asyncio.Task[Any]] = {read_task}
            if cancel_task is not None:
                wait_set.add(cancel_task)

            try:
                done, pending = await asyncio.wait(
                    wait_set,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except BaseException:
                for t in wait_set:
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(BaseException):
                            await t
                raise

            if cancel_task is not None and cancel_task in done:
                for t in pending:
                    t.cancel()
                    with contextlib.suppress(BaseException):
                        await t
                return None, "cancelled"

            if read_task not in done:
                for t in pending:
                    t.cancel()
                    with contextlib.suppress(BaseException):
                        await t
                return None, "timeout"

            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(BaseException):
                    await cancel_task

            msg = await read_task
            if msg is None:
                return None, "eof"

            msg_id = msg.get("id")
            if msg_id == expected_id and "method" not in msg:
                return msg, None

            if msg_id is not None and "method" in msg:
                # Fail-closed rejection for unsolicited agent->client requests (clientCapabilities={})
                with contextlib.suppress(Exception):
                    await _write_json_line(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": msg_id,
                            "error": {"code": -32601, "message": "Client capability not supported"},
                        },
                    )
                continue

            await self._handle_acp_notification(
                msg,
                on_event=on_event,
                summary_chunks=summary_chunks,
                state=state,
            )

    async def _cancel_and_reap(self, proc: Any, session_id: str | None) -> int:
        if session_id:
            with contextlib.suppress(Exception):
                await _write_json_line(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": {"sessionId": session_id},
                    },
                )
            await _close_stdin(proc)
            if getattr(proc, "returncode", None) is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self.cancel_grace_secs)
                except asyncio.TimeoutError:
                    pass
        return await _terminate_process(proc, grace_secs=0.2)

    async def run(
        self,
        task: HarnessTask,
        *,
        prompt: str | None = None,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        """Run the full ACP initialize -> session/new -> session/prompt lifecycle."""
        require_level_zero(task.permission_level)
        loop = asyncio.get_running_loop()
        started_at = loop.time()

        if cancel_event is not None and cancel_event.is_set():
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.ABORTED,
                backend=self.backend,
                error="Aborted before launch: cancel_event already set",
            )

        cwd_resolved = await asyncio.to_thread(_resolve_workdir, self.cwd)
        env = scrub_env(extra_allow=self.env_allow, extra_env=self.env_extra)
        prompt_text = prompt if prompt is not None else _build_task_prompt(task)
        timeout_secs = float(task.config.run_timeout_secs)
        deadline = started_at + timeout_secs

        try:
            proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=str(cwd_resolved),
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=self.stream_limit,
            )
        except OSError as exc:
            err = redact_secrets(f"Failed to start ACP process {self.argv[0]!r}: {exc}")
            await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=self.backend,
                error=err,
                events_count=1,
                duration_secs=max(0.0, loop.time() - started_at),
            )

        if proc.stdin is None or proc.stdout is None:
            await _terminate_process(proc, grace_secs=0.2)
            err = "ACP subprocess missing stdin/stdout pipes"
            await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=self.backend,
                error=err,
                events_count=1,
                duration_secs=max(0.0, loop.time() - started_at),
            )

        stderr_task: asyncio.Task[str] = asyncio.create_task(_drain_stderr(proc.stderr))
        summary_chunks: list[str] = []
        state = {"step": 0, "tool_calls": 0, "events": 0}
        session_id: str | None = None

        async def _finish_with_stderr() -> str:
            if not stderr_task.done():
                try:
                    return await asyncio.wait_for(asyncio.shield(stderr_task), timeout=1.0)
                except Exception:
                    stderr_task.cancel()
                    with contextlib.suppress(BaseException):
                        await stderr_task
                    return ""
            with contextlib.suppress(Exception):
                return await stderr_task
            return ""

        try:
            state["events"] += 1
            await _emit_event(
                on_event,
                HarnessEvent(
                    kind=EventKind.STEP_START,
                    step=0,
                    message=f"Starting ACP session ({self.backend.value})",
                ),
            )

            # 1. initialize
            await _write_json_line(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1, "clientCapabilities": {}},
                },
            )
            init_msg, stop_reason = await self._await_jsonrpc_response(
                proc,
                expected_id=1,
                deadline=deadline,
                cancel_event=cancel_event,
                on_event=on_event,
                summary_chunks=summary_chunks,
                state=state,
            )
            if stop_reason == "cancelled":
                await self._cancel_and_reap(proc, None)
                await _finish_with_stderr()
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=self.backend,
                    error="Cancelled during ACP initialize",
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )
            if stop_reason == "timeout":
                await _terminate_process(proc, grace_secs=0.2)
                await _finish_with_stderr()
                err = f"ACP session timed out after {timeout_secs}s during initialize"
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )
            if init_msg is None or (init_msg.get("error") is not None):
                rc = await _terminate_process(proc, grace_secs=0.2)
                stderr_text = await _finish_with_stderr()
                err = (
                    _format_jsonrpc_error(init_msg["error"])
                    if init_msg is not None and init_msg.get("error") is not None
                    else f"ACP process closed stdout during initialize (exit={rc}): {stderr_text}".strip()
                )
                err = redact_secrets(err)
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            # 2. session/new
            await _write_json_line(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(cwd_resolved), "mcpServers": []},
                },
            )
            new_msg, stop_reason = await self._await_jsonrpc_response(
                proc,
                expected_id=2,
                deadline=deadline,
                cancel_event=cancel_event,
                on_event=on_event,
                summary_chunks=summary_chunks,
                state=state,
            )
            if stop_reason == "cancelled":
                await self._cancel_and_reap(proc, None)
                await _finish_with_stderr()
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=self.backend,
                    error="Cancelled during ACP session/new",
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )
            if stop_reason == "timeout":
                await _terminate_process(proc, grace_secs=0.2)
                await _finish_with_stderr()
                err = f"ACP session timed out after {timeout_secs}s during session/new"
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )
            if new_msg is None or new_msg.get("error") is not None:
                rc = await _terminate_process(proc, grace_secs=0.2)
                stderr_text = await _finish_with_stderr()
                err = (
                    _format_jsonrpc_error(new_msg["error"])
                    if new_msg is not None and new_msg.get("error") is not None
                    else f"ACP process closed stdout during session/new (exit={rc}): {stderr_text}".strip()
                )
                err = redact_secrets(err)
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            new_result = new_msg.get("result")
            if isinstance(new_result, dict):
                raw_sid = new_result.get("sessionId") or new_result.get("session_id")
                if isinstance(raw_sid, str) and raw_sid.strip():
                    session_id = raw_sid.strip()
            if not session_id:
                await _terminate_process(proc, grace_secs=0.2)
                await _finish_with_stderr()
                err = "ACP session/new did not return a valid sessionId"
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            # 3. session/prompt
            await _write_json_line(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": session_id,
                        "prompt": [{"type": "text", "text": prompt_text}],
                    },
                },
            )
            prompt_msg, stop_reason = await self._await_jsonrpc_response(
                proc,
                expected_id=3,
                deadline=deadline,
                cancel_event=cancel_event,
                on_event=on_event,
                summary_chunks=summary_chunks,
                state=state,
            )

            if stop_reason == "cancelled":
                await self._cancel_and_reap(proc, session_id)
                await _finish_with_stderr()
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.STATUS_CHANGE,
                        step=state["step"],
                        message="ACP session aborted by cancel_event",
                        payload={"status": JobStatus.ABORTED.value, "session_id": session_id},
                    ),
                )
                partial_summary, _ = truncate_head_tail(
                    redact_secrets("".join(summary_chunks).strip()),
                    max_chars=task.config.max_output_chars,
                )
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=self.backend,
                    summary=partial_summary,
                    iterations_used=state["tool_calls"],
                    error="Aborted by cancel_event",
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            if stop_reason == "timeout":
                await _terminate_process(proc, grace_secs=0.2)
                await _finish_with_stderr()
                err = f"ACP session timed out after {timeout_secs}s"
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                partial_summary, _ = truncate_head_tail(
                    redact_secrets("".join(summary_chunks).strip()),
                    max_chars=task.config.max_output_chars,
                )
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    summary=partial_summary,
                    iterations_used=state["tool_calls"],
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            await _close_stdin(proc)
            if getattr(proc, "returncode", None) is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            rc = await _terminate_process(proc, grace_secs=0.2)
            stderr_text = await _finish_with_stderr()

            if prompt_msg is None:
                err = redact_secrets(
                    f"ACP process closed stdout before session/prompt response (exit={rc}): {stderr_text}".strip()
                )
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    summary=redact_secrets("".join(summary_chunks).strip()),
                    iterations_used=state["tool_calls"],
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            if prompt_msg.get("error") is not None:
                err = redact_secrets(_format_jsonrpc_error(prompt_msg["error"]))
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.backend,
                    summary=redact_secrets("".join(summary_chunks).strip()),
                    iterations_used=state["tool_calls"],
                    error=err,
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            prompt_result = prompt_msg.get("result")
            if isinstance(prompt_result, dict) and prompt_result.get("stopReason") == "cancelled":
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=self.backend,
                    summary=redact_secrets("".join(summary_chunks).strip()),
                    iterations_used=state["tool_calls"],
                    error="ACP agent reported stopReason=cancelled",
                    events_count=state["events"],
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            raw_summary = "".join(summary_chunks).strip()
            if not raw_summary and isinstance(prompt_result, dict):
                raw_summary = _extract_any_text(
                    prompt_result.get("summary")
                    or prompt_result.get("text")
                    or prompt_result.get("output")
                    or prompt_result.get("content")
                ).strip()
            summary, _ = truncate_head_tail(
                redact_secrets(raw_summary),
                max_chars=task.config.max_output_chars,
            )
            iterations = max(state["tool_calls"], 1)
            state["events"] += 1
            await _emit_event(
                on_event,
                HarnessEvent(
                    kind=EventKind.DONE,
                    step=state["step"],
                    message=summary or "ACP session completed",
                    payload={"iterations_used": iterations, "session_id": session_id},
                ),
            )
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                backend=self.backend,
                summary=summary,
                iterations_used=iterations,
                events_count=state["events"],
                duration_secs=max(0.0, loop.time() - started_at),
            )
        except BaseException:
            await _terminate_process(proc, grace_secs=0.2)
            if not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(BaseException):
                    await stderr_task
            raise


async def _run_streaming_ndjson_cli(
    *,
    argv: Sequence[str],
    cwd: Path,
    task: HarnessTask,
    backend: BackendKind,
    env_allow: Iterable[str],
    env_extra: Mapping[str, str] | None,
    on_event: EventCallback | None,
    cancel_event: asyncio.Event | None,
    line_handler: Any,
    initial_stdin_json: Mapping[str, Any] | None = None,
    cancel_stdin_json: Mapping[str, Any] | None = None,
    should_stop_fn: Any = None,
    state: dict[str, Any],
) -> HarnessRunResult:
    """Shared async NDJSON line-streaming subprocess runner with cancel/timeout/redaction."""
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    validated_argv = _validate_argv(argv)
    cwd_resolved = await asyncio.to_thread(_resolve_workdir, cwd)
    env = scrub_env(extra_allow=env_allow, extra_env=env_extra)
    timeout_secs = float(task.config.run_timeout_secs)
    deadline = started_at + timeout_secs

    stdin_mode = asyncio.subprocess.PIPE if initial_stdin_json is not None else asyncio.subprocess.DEVNULL
    try:
        proc = await asyncio.create_subprocess_exec(
            *validated_argv,
            cwd=str(cwd_resolved),
            env=env,
            stdin=stdin_mode,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=DEFAULT_STREAM_LIMIT,
        )
    except OSError as exc:
        err = redact_secrets(f"Failed to start {validated_argv[0]!r}: {exc}")
        await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
        return HarnessRunResult(
            task_id=task.task_id,
            status=JobStatus.FAILED,
            backend=backend,
            error=err,
            events_count=1,
            duration_secs=max(0.0, loop.time() - started_at),
        )

    if proc.stdout is None:
        await _terminate_process(proc, grace_secs=0.2)
        err = f"Subprocess {validated_argv[0]!r} missing stdout pipe"
        await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
        return HarnessRunResult(
            task_id=task.task_id,
            status=JobStatus.FAILED,
            backend=backend,
            error=err,
            events_count=1,
            duration_secs=max(0.0, loop.time() - started_at),
        )

    stderr_task: asyncio.Task[str] = asyncio.create_task(_drain_stderr(proc.stderr))
    cancelled = False
    timed_out = False
    stopped_cleanly = False

    async def _finish_stderr() -> str:
        if not stderr_task.done():
            try:
                return await asyncio.wait_for(asyncio.shield(stderr_task), timeout=1.0)
            except Exception:
                stderr_task.cancel()
                with contextlib.suppress(BaseException):
                    await stderr_task
                return ""
        with contextlib.suppress(Exception):
            return await stderr_task
        return ""

    try:
        if initial_stdin_json is not None:
            await _write_json_line(proc, initial_stdin_json)

        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if should_stop_fn is not None and should_stop_fn():
                stopped_cleanly = True
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                timed_out = True
                break

            read_task: asyncio.Task[bytes] = asyncio.create_task(_read_line_resilient(proc.stdout))
            cancel_task: asyncio.Task[bool] | None = (
                asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
            )
            wait_set: set[asyncio.Task[Any]] = {read_task}
            if cancel_task is not None:
                wait_set.add(cancel_task)

            try:
                done, pending = await asyncio.wait(
                    wait_set,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except BaseException:
                for t in wait_set:
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(BaseException):
                            await t
                raise

            if cancel_task is not None and cancel_task in done:
                cancelled = True
                for t in pending:
                    t.cancel()
                    with contextlib.suppress(BaseException):
                        await t
                break

            if read_task not in done:
                timed_out = True
                for t in pending:
                    t.cancel()
                    with contextlib.suppress(BaseException):
                        await t
                break

            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(BaseException):
                    await cancel_task

            raw = await read_task
            if not raw:
                break

            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                logger.debug(
                    "Ignoring malformed non-JSON stdout line from %s: %s",
                    backend.value,
                    redact_secrets(line[:200]),
                )
                continue
            if not isinstance(parsed, dict):
                continue

            await line_handler(parsed)
            if should_stop_fn is not None and should_stop_fn():
                stopped_cleanly = True
                break

        if cancelled:
            if cancel_stdin_json is not None:
                with contextlib.suppress(Exception):
                    await _write_json_line(proc, cancel_stdin_json)
            await _close_stdin(proc)
            if cancel_stdin_json is not None and getattr(proc, "returncode", None) is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            await _terminate_process(proc, grace_secs=0.3)
            await _finish_stderr()
            state["events"] += 1
            await _emit_event(
                on_event,
                HarnessEvent(
                    kind=EventKind.STATUS_CHANGE,
                    step=state["step"],
                    message=f"{backend.value} run aborted by cancel_event",
                    payload={"status": JobStatus.ABORTED.value},
                ),
            )
            partial_summary, _ = truncate_head_tail(
                redact_secrets("".join(state["summary_chunks"]).strip()),
                max_chars=task.config.max_output_chars,
            )
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.ABORTED,
                backend=backend,
                summary=partial_summary,
                iterations_used=int(state["iterations"]),
                error="Aborted by cancel_event",
                events_count=int(state["events"]),
                duration_secs=max(0.0, loop.time() - started_at),
            )

        if timed_out:
            await _close_stdin(proc)
            await _terminate_process(proc, grace_secs=0.2)
            await _finish_stderr()
            err = f"{backend.value} timed out after {timeout_secs}s"
            state["events"] += 1
            await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err))
            partial_summary, _ = truncate_head_tail(
                redact_secrets("".join(state["summary_chunks"]).strip()),
                max_chars=task.config.max_output_chars,
            )
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=backend,
                summary=partial_summary,
                iterations_used=int(state["iterations"]),
                error=err,
                events_count=int(state["events"]),
                duration_secs=max(0.0, loop.time() - started_at),
            )

        await _close_stdin(proc)
        if getattr(proc, "returncode", None) is None:
            remaining_wait = max(0.2, min(2.0, deadline - loop.time()))
            try:
                await asyncio.wait_for(proc.wait(), timeout=remaining_wait)
            except asyncio.TimeoutError:
                pass
        rc = await _terminate_process(proc, grace_secs=0.2)
        stderr_text = await _finish_stderr()

        raw_summary = str(state.get("final_result") or "".join(state["summary_chunks"])).strip()
        summary, _ = truncate_head_tail(
            redact_secrets(raw_summary),
            max_chars=task.config.max_output_chars,
        )
        raw_error = str(state.get("error") or "").strip()
        is_failure = bool(state.get("is_error")) or (rc != 0 and not stopped_cleanly)
        if is_failure:
            err_msg = raw_error or stderr_text or f"{backend.value} exited with code {rc}"
            err_out, _ = truncate_head_tail(
                redact_secrets(err_msg),
                max_chars=task.config.max_output_chars,
            )
            if not state.get("error_emitted"):
                state["events"] += 1
                await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err_out))
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=backend,
                summary=summary,
                iterations_used=int(state["iterations"]),
                error=err_out,
                events_count=int(state["events"]),
                duration_secs=max(0.0, loop.time() - started_at),
            )

        iterations = max(int(state["iterations"]), 1 if (summary or state["step"] > 0) else 0)
        if not state.get("done_emitted"):
            state["events"] += 1
            await _emit_event(
                on_event,
                HarnessEvent(
                    kind=EventKind.DONE,
                    step=state["step"],
                    message=summary or f"{backend.value} completed",
                    payload={"iterations_used": iterations},
                ),
            )
        return HarnessRunResult(
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            backend=backend,
            summary=summary,
            iterations_used=iterations,
            events_count=int(state["events"]),
            duration_secs=max(0.0, loop.time() - started_at),
        )
    except BaseException:
        await _close_stdin(proc)
        await _terminate_process(proc, grace_secs=0.2)
        if not stderr_task.done():
            stderr_task.cancel()
            with contextlib.suppress(BaseException):
                await stderr_task
        raise


class OpenCodeBackend:
    """External OpenCode CLI backend supporting ACP and JSON-stream CLI modes."""

    kind: BackendKind = BackendKind.OPENCODE

    def __init__(
        self,
        mode: Literal["acp", "cli_json"] = "acp",
        binary_override: str | None = None,
        extra_env_allow: Iterable[str] = (),
    ) -> None:
        if mode not in ("acp", "cli_json"):
            raise ValueError(f"Unsupported OpenCodeBackend mode {mode!r}; expected 'acp' or 'cli_json'")
        self.mode: Literal["acp", "cli_json"] = mode
        self.binary_override = binary_override
        self.extra_env_allow = tuple(extra_env_allow)
        self.env_allow = _merge_env_allow(OPENCODE_ENV_ALLOW, self.extra_env_allow)

    async def is_available(self) -> tuple[bool, str]:
        return await asyncio.to_thread(_resolve_binary, "opencode", self.binary_override)

    async def execute(
        self,
        task: HarnessTask,
        workdir: Path,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        require_level_zero(task.permission_level)
        model_override = _validate_model_override(task.config.model_override)
        available, bin_or_reason = await asyncio.to_thread(
            _select_and_resolve_binary,
            default_name="opencode",
            binary_override=self.binary_override,
            external_cli_bin=task.config.external_cli_bin,
        )
        if cancel_event is not None and cancel_event.is_set():
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.ABORTED,
                backend=self.kind,
                error="Aborted before launch: cancel_event already set",
            )
        if not available:
            err = redact_secrets(bin_or_reason)
            await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=self.kind,
                error=err,
                events_count=1,
            )

        prompt = _build_task_prompt(task)
        env_extra = {"OPENCODE_MODEL": model_override} if model_override else None

        if self.mode == "acp":
            session = ACPClientSession(
                [bin_or_reason, "acp"],
                cwd=Path(workdir),
                backend=self.kind,
                env_allow=self.env_allow,
                env_extra=env_extra,
            )
            return await session.run(
                task,
                prompt=prompt,
                on_event=on_event,
                cancel_event=cancel_event,
            )

        argv = [bin_or_reason, "run", "--format", "json"]
        if model_override:
            argv.extend(["--model", model_override])
        argv.extend(["--", prompt])

        state: dict[str, Any] = {
            "step": 0,
            "iterations": 0,
            "events": 0,
            "summary_chunks": [],
            "final_result": "",
            "error": "",
            "is_error": False,
            "error_emitted": False,
            "done_emitted": False,
        }

        async def _handle_opencode_json(ev: dict[str, Any]) -> None:
            ev_type = str(ev.get("type") or "")
            part = _as_dict(ev.get("part"))

            if ev_type == "step_start":
                state["step"] += 1
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.STEP_START,
                        step=state["step"],
                        message="OpenCode step started",
                        payload=part or ev,
                    ),
                )
                return

            if ev_type == "text":
                text = _extract_any_text(part.get("text") if "text" in part else (ev.get("text") or ev.get("content")))
                if text:
                    state["summary_chunks"].append(text)
                return

            if ev_type in ("reasoning", "thinking", "thought"):
                thought = _extract_any_text(
                    part.get("text") if "text" in part else (ev.get("text") or ev.get("thinking"))
                )
                if thought:
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.THOUGHT,
                            step=state["step"],
                            message=thought,
                            payload={"type": ev_type},
                        ),
                    )
                return

            if ev_type in ("tool_use", "tool_call"):
                state["step"] += 1
                tool_state = _as_dict(part.get("state"))
                tool_name = str(part.get("tool") or part.get("name") or ev.get("tool") or ev.get("name") or "tool")
                call_id = str(part.get("callID") or ev.get("callID") or ev.get("id") or "")
                tool_input = tool_state.get("input", part.get("input", ev.get("input", ev.get("arguments"))))
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.TOOL_CALL,
                        step=state["step"],
                        message=tool_name,
                        payload={"tool_call_id": call_id, "name": tool_name, "input": tool_input},
                    ),
                )
                if tool_state and ("output" in tool_state or "error" in tool_state):
                    out_text = _extract_any_text(tool_state.get("output") or tool_state.get("error") or "")
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.TOOL_RESULT,
                            step=state["step"],
                            message=out_text or str(tool_state.get("status") or "completed"),
                            payload={
                                "tool_call_id": call_id,
                                "name": tool_name,
                                "status": tool_state.get("status"),
                                "output": out_text,
                            },
                        ),
                    )
                return

            if ev_type == "tool_result":
                tool_name = str(part.get("tool") or ev.get("tool") or ev.get("name") or "tool")
                call_id = str(part.get("callID") or ev.get("callID") or ev.get("id") or "")
                out_text = _extract_any_text(
                    part.get("output") if "output" in part else (ev.get("output") or ev.get("result"))
                )
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.TOOL_RESULT,
                        step=state["step"],
                        message=out_text or tool_name,
                        payload={"tool_call_id": call_id, "name": tool_name, "output": out_text},
                    ),
                )
                return

            if ev_type == "step_finish":
                state["iterations"] += 1
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.CHECKPOINT,
                        step=state["step"],
                        message=f"OpenCode step finished ({state['iterations']})",
                        payload={"reason": part.get("reason") or ev.get("reason")},
                    ),
                )
                return

            if ev_type == "error":
                err_msg = _extract_any_text(
                    ev.get("error") or part.get("error") or ev.get("message") or "OpenCode error"
                )
                state["is_error"] = True
                state["error"] = err_msg
                state["error_emitted"] = True
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err_msg),
                )

        return await _run_streaming_ndjson_cli(
            argv=argv,
            cwd=Path(workdir),
            task=task,
            backend=self.kind,
            env_allow=self.env_allow,
            env_extra=env_extra,
            on_event=on_event,
            cancel_event=cancel_event,
            line_handler=_handle_opencode_json,
            state=state,
        )


class PiBackend:
    """External Pi coding-agent CLI backend supporting cli_json, acp, and rpc modes."""

    kind: BackendKind = BackendKind.PI

    def __init__(
        self,
        mode: Literal["cli_json", "acp", "rpc"] = "cli_json",
        binary_override: str | None = None,
        extra_env_allow: Iterable[str] = (),
    ) -> None:
        if mode not in ("cli_json", "acp", "rpc"):
            raise ValueError(f"Unsupported PiBackend mode {mode!r}; expected 'cli_json', 'acp', or 'rpc'")
        self.mode: Literal["cli_json", "acp", "rpc"] = mode
        self.binary_override = binary_override
        self.extra_env_allow = tuple(extra_env_allow)
        self.env_allow = _merge_env_allow(PI_ENV_ALLOW, self.extra_env_allow)

    async def is_available(self) -> tuple[bool, str]:
        return await asyncio.to_thread(_resolve_binary, "pi", self.binary_override)

    async def execute(
        self,
        task: HarnessTask,
        workdir: Path,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        require_level_zero(task.permission_level)
        model_override = _validate_model_override(task.config.model_override)
        available, bin_or_reason = await asyncio.to_thread(
            _select_and_resolve_binary,
            default_name="pi",
            binary_override=self.binary_override,
            external_cli_bin=task.config.external_cli_bin,
        )
        if cancel_event is not None and cancel_event.is_set():
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.ABORTED,
                backend=self.kind,
                error="Aborted before launch: cancel_event already set",
            )
        if not available:
            err = redact_secrets(bin_or_reason)
            await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=self.kind,
                error=err,
                events_count=1,
            )

        prompt = _build_task_prompt(task)

        if self.mode == "acp":
            session = ACPClientSession(
                [bin_or_reason, "acp"],
                cwd=Path(workdir),
                backend=self.kind,
                env_allow=self.env_allow,
            )
            return await session.run(
                task,
                prompt=prompt,
                on_event=on_event,
                cancel_event=cancel_event,
            )

        if self.mode == "cli_json":
            argv = [bin_or_reason, "--mode", "json", "-p"]
            if model_override:
                argv.extend(["--model", model_override])
            if prompt.startswith("-"):
                argv.append("--")
            argv.append(prompt)
            initial_stdin = None
            cancel_stdin = None
        else:
            argv = [bin_or_reason, "--mode", "rpc"]
            if model_override:
                argv.extend(["--model", model_override])
            initial_stdin = {"type": "prompt", "message": prompt}
            cancel_stdin = {"type": "abort"}

        state: dict[str, Any] = {
            "step": 0,
            "iterations": 0,
            "events": 0,
            "summary_chunks": [],
            "final_result": "",
            "error": "",
            "is_error": False,
            "error_emitted": False,
            "done_emitted": False,
            "saw_delta": False,
            "agent_ended": False,
        }

        def _extract_pi_assistant_text(messages_obj: Any) -> str:
            if not isinstance(messages_obj, list):
                return ""
            for msg in reversed(messages_obj):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    text = _extract_any_text(msg.get("content") or msg.get("text"))
                    if text:
                        return text
            return ""

        async def _handle_pi_event(ev: dict[str, Any]) -> None:
            ev_type = str(ev.get("type") or "")

            if ev_type == "turn_start":
                state["step"] += 1
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(kind=EventKind.STEP_START, step=state["step"], message="Pi turn started"),
                )
                return

            if ev_type == "message_start":
                state["saw_delta"] = False
                return

            if ev_type == "message_update":
                sub = _as_dict(ev.get("assistantMessageEvent"))
                sub_type = str(sub.get("type") or ev.get("event") or "")
                if "thinking" in sub_type or "thought" in sub_type or "thinking" in ev:
                    thought = _extract_any_text(
                        sub.get("delta")
                        or sub.get("content")
                        or sub.get("text")
                        or ev.get("thinking")
                        or ev.get("delta")
                    )
                    if thought:
                        state["events"] += 1
                        await _emit_event(
                            on_event,
                            HarnessEvent(
                                kind=EventKind.THOUGHT,
                                step=state["step"],
                                message=thought,
                                payload={"type": ev_type, "subtype": sub_type},
                            ),
                        )
                    return

                delta = sub.get("delta") if "delta" in sub else ev.get("delta")
                if isinstance(delta, str) and delta:
                    state["saw_delta"] = True
                    state["summary_chunks"].append(delta)
                    return

                if not state["saw_delta"]:
                    text = _extract_any_text(
                        sub.get("content")
                        or sub.get("text")
                        or ev.get("text")
                        or ev.get("content")
                        or ev.get("message")
                    )
                    if text:
                        state["summary_chunks"].append(text)
                return

            if ev_type == "message_end":
                msg = _as_dict(ev.get("message"))
                if not state["saw_delta"] and msg.get("role") == "assistant":
                    text = _extract_any_text(msg.get("content") or msg.get("text"))
                    if text:
                        state["summary_chunks"].append(text)
                state["saw_delta"] = False
                err_msg = msg.get("errorMessage")
                if isinstance(err_msg, str) and err_msg:
                    state["is_error"] = True
                    state["error"] = err_msg
                return

            if ev_type == "tool_execution_start":
                state["step"] += 1
                tool_name = str(ev.get("toolName") or ev.get("tool") or ev.get("name") or "tool")
                tool_id = str(ev.get("toolCallId") or ev.get("id") or "")
                args = ev.get("args") if "args" in ev else ev.get("arguments", ev.get("input"))
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.TOOL_CALL,
                        step=state["step"],
                        message=tool_name,
                        payload={"tool_call_id": tool_id, "name": tool_name, "args": args},
                    ),
                )
                return

            if ev_type == "tool_execution_end":
                tool_name = str(ev.get("toolName") or ev.get("tool") or ev.get("name") or "tool")
                tool_id = str(ev.get("toolCallId") or ev.get("id") or "")
                is_err = bool(ev.get("isError", False))
                result_text = _extract_any_text(ev.get("result") or ev.get("output") or "")
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.TOOL_RESULT,
                        step=state["step"],
                        message=result_text or tool_name,
                        payload={
                            "tool_call_id": tool_id,
                            "name": tool_name,
                            "is_error": is_err,
                            "output": result_text,
                        },
                    ),
                )
                return

            if ev_type == "turn_end":
                state["iterations"] += 1
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.CHECKPOINT,
                        step=state["step"],
                        message=f"Pi turn {state['iterations']} completed",
                        payload={"turn": state["iterations"]},
                    ),
                )
                return

            if ev_type == "response":
                if ev.get("success") is False:
                    err_msg = _extract_any_text(ev.get("error") or "Pi RPC command failed")
                    state["is_error"] = True
                    state["error"] = err_msg
                    state["error_emitted"] = True
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err_msg),
                    )
                    if self.mode == "rpc":
                        state["agent_ended"] = True
                return

            if ev_type == "agent_end":
                state["agent_ended"] = True
                if not state["summary_chunks"]:
                    fallback_text = _extract_pi_assistant_text(ev.get("messages"))
                    if fallback_text:
                        state["summary_chunks"].append(fallback_text)
                err_val = ev.get("error") or ev.get("errorMessage")
                if err_val:
                    err_msg = _extract_any_text(err_val)
                    state["is_error"] = True
                    state["error"] = err_msg
                    state["error_emitted"] = True
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err_msg),
                    )
                else:
                    summary_now = "".join(state["summary_chunks"]).strip()
                    state["done_emitted"] = True
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.DONE,
                            step=state["step"],
                            message=summary_now or "Pi agent completed",
                            payload={"iterations_used": max(state["iterations"], 1)},
                        ),
                    )
                return

            if ev_type == "error":
                err_msg = _extract_any_text(ev.get("error") or ev.get("message") or "Pi error")
                state["is_error"] = True
                state["error"] = err_msg
                state["error_emitted"] = True
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(kind=EventKind.ERROR, step=state["step"], message=err_msg),
                )

        def _should_stop() -> bool:
            return self.mode == "rpc" and bool(state["agent_ended"])

        return await _run_streaming_ndjson_cli(
            argv=argv,
            cwd=Path(workdir),
            task=task,
            backend=self.kind,
            env_allow=self.env_allow,
            env_extra=None,
            on_event=on_event,
            cancel_event=cancel_event,
            line_handler=_handle_pi_event,
            initial_stdin_json=initial_stdin,
            cancel_stdin_json=cancel_stdin,
            should_stop_fn=_should_stop,
            state=state,
        )
