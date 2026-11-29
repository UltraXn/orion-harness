from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from coding_harness.backends.acp_cli import (
    _as_dict,
    _build_task_prompt,
    _emit_event,
    _extract_any_text,
    _merge_env_allow,
    _resolve_binary,
    _run_streaming_ndjson_cli,
    _select_and_resolve_binary,
    _validate_model_override,
)
from coding_harness.contracts import (
    BackendKind,
    EventCallback,
    EventKind,
    HarnessEvent,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
)
from coding_harness.safety import SecurityViolationError, redact_secrets, require_level_zero

CLAUDE_ENV_ALLOW: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "XDG_CONFIG_HOME",
    "CLAUDE_CONFIG_DIR",
)

DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = (
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "Bash(pytest:*)",
    "Bash(ruff:*)",
    "Bash(mypy:*)",
    "Bash(git status)",
    "Bash(git diff:*)",
)

_FORBIDDEN_CLAUDE_FLAG = "--dangerously-skip-permissions"
_FORBIDDEN_CLAUDE_TOOL_SUBSTRINGS: tuple[str, ...] = (
    "--dangerously-skip-permissions",
    "--permission-mode",
    "bypasspermissions",
)


class ClaudeCodeBackend:
    """Fail-closed Claude Code CLI backend using stream-json output and explicit --allowedTools."""

    kind: BackendKind = BackendKind.CLAUDE_CODE
    DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS

    def __init__(
        self,
        binary_override: str | None = None,
        allowed_tools: Sequence[str] | None = None,
        extra_env_allow: Iterable[str] = (),
    ) -> None:
        self.binary_override = binary_override
        if allowed_tools is None:
            self.allowed_tools: tuple[str, ...] = self.DEFAULT_ALLOWED_TOOLS
        else:
            if isinstance(allowed_tools, str | bytes):
                raise ValueError("allowed_tools must be a sequence of tool names, not a string")
            cleaned = tuple(str(tool).strip() for tool in allowed_tools if str(tool).strip())
            if not cleaned:
                raise ValueError("allowed_tools cannot be empty under fail-closed policy")
            self.allowed_tools = cleaned
        for tool in self.allowed_tools:
            if tool.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in tool):
                raise SecurityViolationError(f"Blocked invalid/flag-like allowed_tools entry: {tool!r}")
            low = tool.lower()
            if any(bad in low for bad in _FORBIDDEN_CLAUDE_TOOL_SUBSTRINGS):
                raise SecurityViolationError(f"Forbidden permission bypass token in allowed_tools: {tool!r}")
        self.extra_env_allow = tuple(extra_env_allow)
        self.env_allow = _merge_env_allow(CLAUDE_ENV_ALLOW, self.extra_env_allow)

    async def is_available(self) -> tuple[bool, str]:
        return await asyncio.to_thread(_resolve_binary, "claude", self.binary_override)

    def build_argv(self, bin_path: str, task: HarnessTask, *, prompt: str | None = None) -> list[str]:
        """Build fail-closed Claude Code CLI argv without --dangerously-skip-permissions."""
        model = _validate_model_override(task.config.model_override)
        prompt_text = prompt if prompt is not None else _build_task_prompt(task)
        argv = [
            bin_path,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            str(task.config.max_iterations),
            "--allowedTools",
            ",".join(self.allowed_tools),
        ]
        if model:
            argv.extend(["--model", model])
        argv.extend(["--", prompt_text])
        if _FORBIDDEN_CLAUDE_FLAG in argv[:-1]:
            raise SecurityViolationError(f"Refusing to launch Claude Code with {_FORBIDDEN_CLAUDE_FLAG!r}")
        return argv

    async def execute(
        self,
        task: HarnessTask,
        workdir: Path,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        require_level_zero(task.permission_level)
        _validate_model_override(task.config.model_override)
        available, bin_or_reason = await asyncio.to_thread(
            _select_and_resolve_binary,
            default_name="claude",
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

        argv = self.build_argv(bin_or_reason, task)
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

        async def _handle_claude_event(ev: dict[str, Any]) -> None:
            ev_type = str(ev.get("type") or "")

            if ev_type == "system":
                subtype = str(ev.get("subtype") or "init")
                state["events"] += 1
                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.STEP_START,
                        step=state["step"],
                        message=f"Claude Code {subtype}",
                        payload={
                            "subtype": subtype,
                            "session_id": ev.get("session_id"),
                            "model": ev.get("model"),
                        },
                    ),
                )
                return

            if ev_type == "assistant":
                msg = _as_dict(ev.get("message"))
                content = msg.get("content") if "content" in msg else ev.get("content")
                if isinstance(content, str):
                    if content:
                        state["summary_chunks"].append(content)
                    return
                if not isinstance(content, list):
                    return
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "")
                    if btype == "thinking":
                        thought = str(block.get("thinking") or block.get("text") or "")
                        if thought:
                            state["events"] += 1
                            await _emit_event(
                                on_event,
                                HarnessEvent(
                                    kind=EventKind.THOUGHT,
                                    step=state["step"],
                                    message=thought,
                                    payload={"source": "claude_code"},
                                ),
                            )
                    elif btype == "text":
                        text = str(block.get("text") or "")
                        if text:
                            state["summary_chunks"].append(text)
                    elif btype == "tool_use":
                        state["step"] += 1
                        tool_name = str(block.get("name") or "tool")
                        tool_id = str(block.get("id") or "")
                        raw_input = block.get("input")
                        tool_input = raw_input if isinstance(raw_input, dict) else {}
                        state["events"] += 1
                        await _emit_event(
                            on_event,
                            HarnessEvent(
                                kind=EventKind.TOOL_CALL,
                                step=state["step"],
                                message=tool_name,
                                payload={
                                    "tool_call_id": tool_id,
                                    "name": tool_name,
                                    "input": tool_input,
                                },
                            ),
                        )
                return

            if ev_type == "user":
                msg = _as_dict(ev.get("message"))
                content = msg.get("content") if "content" in msg else ev.get("content")
                if not isinstance(content, list):
                    return
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    tool_id = str(block.get("tool_use_id") or "")
                    is_err = bool(block.get("is_error", False))
                    output_text = _extract_any_text(block.get("content"))
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.TOOL_RESULT,
                            step=state["step"],
                            message=output_text or ("tool_result error" if is_err else "tool_result"),
                            payload={
                                "tool_call_id": tool_id,
                                "is_error": is_err,
                                "output": output_text,
                            },
                        ),
                    )
                return

            if ev_type == "result":
                subtype = str(ev.get("subtype") or "")
                num_turns = ev.get("num_turns")
                if isinstance(num_turns, int) and not isinstance(num_turns, bool) and num_turns >= 0:
                    state["iterations"] = num_turns
                result_val = ev.get("result")
                result_text = _extract_any_text(result_val) if result_val is not None else ""
                if result_text:
                    state["final_result"] = result_text

                is_err = bool(ev.get("is_error", False)) or subtype.startswith("error")
                if is_err:
                    err_text = result_text or _extract_any_text(ev.get("errors") or ev.get("error") or subtype)
                    state["is_error"] = True
                    state["error"] = err_text or "Claude Code execution failed"
                    state["error_emitted"] = True
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.ERROR,
                            step=state["step"],
                            message=state["error"],
                            payload={"subtype": subtype, "num_turns": state["iterations"]},
                        ),
                    )
                else:
                    summary_msg = result_text or "".join(state["summary_chunks"]).strip() or "Claude Code completed"
                    state["done_emitted"] = True
                    state["events"] += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.DONE,
                            step=state["step"],
                            message=summary_msg,
                            payload={"subtype": subtype, "iterations_used": state["iterations"]},
                        ),
                    )
                return

            if ev_type == "error":
                err_obj = ev.get("error") or ev.get("message") or "Claude Code stream error"
                err_msg = _extract_any_text(err_obj)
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
            env_extra=None,
            on_event=on_event,
            cancel_event=cancel_event,
            line_handler=_handle_claude_event,
            state=state,
        )
