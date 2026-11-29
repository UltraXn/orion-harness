"""Native HybridInferenceEngine-backed coding agent loop with deterministic KV-cache tool schemas."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import inspect
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coding_harness.backends import register_backend
from coding_harness.context_budget import (
    build_initial_messages,
    compact_messages,
    extract_thoughts,
    fingerprint_tool_calls,
    strip_split_markers,
)
from coding_harness.contracts import (
    BackendKind,
    EventCallback,
    EventKind,
    HarnessEvent,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
    ToolCallRecord,
    ToolResult,
    VerificationReport,
)
from coding_harness.fs_tools import (
    apply_unified_diff,
    create_file,
    edit_hashlines,
    list_files,
    read_hashlines,
    search_grep,
)
from coding_harness.safety import (
    SecurityViolationError,
    is_protected_path,
    redact_secrets,
    require_level_zero,
    truncate_head_tail,
    validate_agent_test_argv,
)
from coding_harness.verifier import check_pytest, resolve_python_executable, verify_worktree
from coding_harness.worktree_ops import get_changed_files, get_diff, get_status, run_worktree_cmd

logger = logging.getLogger("orionXn.coding_harness.backends.native")

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_hashlines",
        "list_files",
        "search_grep",
        "git_status",
        "git_diff",
    }
)

# Tool schemas strictly sorted alphabetically by function.name for KV-cache prefix stability.
CODING_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "apply_unified_diff",
            "description": "Atomically validate and apply a unified diff across one or more workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "diff_text": {"type": "string", "description": "Valid unified diff text."},
                },
                "required": ["diff_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create or overwrite a non-protected file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {"type": "string", "description": "Relative path inside the workspace."},
                    "content": {"type": "string", "description": "Full UTF-8 text content to write."},
                    "overwrite": {
                        "type": "boolean",
                        "description": "Set true to overwrite an existing file.",
                        "default": False,
                    },
                },
                "required": ["rel_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_hashlines",
            "description": "Apply deterministic line edits validated against L{no}:{hash3} hashes from read_hashlines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {"type": "string", "description": "Relative path inside the workspace."},
                    "edits": {
                        "type": "array",
                        "description": "Non-overlapping line edit operations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_line": {"type": "integer", "minimum": 1},
                                "start_hash": {"type": "string"},
                                "end_line": {"type": "integer", "minimum": 1},
                                "end_hash": {"type": "string"},
                                "new_content": {"type": "string"},
                            },
                            "required": ["start_line", "start_hash", "new_content"],
                        },
                    },
                },
                "required": ["rel_path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Mark coding complete, triggering automated verification before accepting completion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise factual summary of changes and test results.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Inspect the current workspace unified diff (including untracked files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_ref": {"type": "string", "description": "Optional git base reference to diff against."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_status",
            "description": "Inspect git branch and staged, modified, untracked, and deleted files.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List non-protected files in the workspace, respecting .gitignore when in a git repo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Optional glob pattern filter."},
                    "max_results": {"type": "integer", "minimum": 1, "default": 500},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_hashlines",
            "description": "Read a workspace file as `L{no}:{hash3} | {content}` lines for safe editing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {"type": "string", "description": "Relative path inside the workspace."},
                    "start_line": {"type": "integer", "minimum": 1, "default": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "default": 200},
                },
                "required": ["rel_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run test or lint checks inside the workspace using an argv list (no shell string).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional argv command list, e.g. ['pytest', '-q', 'tests/test_app.py'].",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_grep",
            "description": "Search workspace files for literal text or regular expression matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text or regex pattern to search."},
                    "glob": {"type": "string", "description": "Optional file glob filter."},
                    "regex": {"type": "boolean", "default": False},
                    "case_sensitive": {"type": "boolean", "default": True},
                    "max_matches": {"type": "integer", "minimum": 1, "default": 100},
                },
                "required": ["query"],
            },
        },
    },
]


def _redact_nested(value: Any, *, _depth: int = 0) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if _depth >= 8:
        if isinstance(value, dict | list | tuple):
            return redact_secrets(str(value))
        return value
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else k): _redact_nested(v, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_nested(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_nested(item, _depth=_depth + 1) for item in value)
    return value


async def _emit_event(on_event: EventCallback | None, event: HarnessEvent) -> None:
    event.message = redact_secrets(event.message)
    if event.payload:
        redacted_payload = _redact_nested(event.payload)
        if isinstance(redacted_payload, dict):
            event.payload = redacted_payload
    if on_event is None:
        return
    try:
        maybe_awaitable = on_event(event)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
    except Exception as exc:
        logger.debug("Observer callback failed on %s event: %s", event.kind.value, exc)


def _format_failed_verification(report: VerificationReport) -> str:
    lines = ["Verification failed. Fix the issues below before finishing:"]
    if report.error_signature:
        lines.append(f"error_signature={report.error_signature}")
    for chk in report.checks:
        if not chk.passed:
            lines.append(f"- [{chk.name}] (rc={chk.returncode}) {chk.summary}")
            if chk.details:
                snippet, _ = truncate_head_tail(redact_secrets(chk.details), max_chars=2500)
                lines.append(snippet)
    return redact_secrets("\n".join(lines))


def _rewrite_command_python(cmd: Sequence[str], py_exe: str) -> list[str]:
    args = list(cmd)
    if not args:
        return args
    head_name = Path(args[0]).name.lower()
    if head_name in ("pytest", "pytest.exe"):
        return [py_exe, "-m", "pytest", *args[1:]]
    if head_name in ("python", "python3", "python.exe", "python3.exe"):
        return [py_exe, *args[1:]]
    return args


def _parse_tool_calls(
    raw_tool_calls: Sequence[Any],
    step: int,
) -> tuple[list[ToolCallRecord], dict[str, str], list[dict[str, Any]]]:
    records: list[ToolCallRecord] = []
    parse_errors: dict[str, str] = {}
    normalized_raw: list[dict[str, Any]] = []

    for idx, raw_tc in enumerate(raw_tool_calls):
        if not isinstance(raw_tc, dict):
            tc_id = f"call_{step}_{idx}"
            records.append(ToolCallRecord(tool_call_id=tc_id, name="", arguments={"_raw": str(raw_tc)}))
            parse_errors[tc_id] = "Malformed tool_call entry (expected dict)"
            normalized_raw.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": "", "arguments": "{}"},
                }
            )
            continue

        tc_id = str(raw_tc.get("id") or f"call_{step}_{idx}")
        raw_fn = raw_tc.get("function")
        fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else {}
        name = str(fn.get("name") or raw_tc.get("name") or "")
        raw_args = fn.get("arguments") if "arguments" in fn else raw_tc.get("arguments")

        parsed_args: dict[str, Any]
        raw_args_str: str
        if raw_args is None or raw_args == "":
            parsed_args = {}
            raw_args_str = "{}"
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
            raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str):
            raw_args_str = raw_args
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    parsed_args = loaded
                else:
                    parsed_args = {"_raw_invalid": raw_args}
                    parse_errors[tc_id] = (
                        f"Tool {name!r} arguments JSON must be an object (got {type(loaded).__name__})"
                    )
            except json.JSONDecodeError as exc:
                parsed_args = {"_raw_invalid": raw_args}
                parse_errors[tc_id] = f"Invalid JSON arguments for tool {name!r}: {exc}"
        else:
            raw_args_str = json.dumps({"_raw": str(raw_args)}, ensure_ascii=False)
            parsed_args = {"_raw_invalid": str(raw_args)}
            parse_errors[tc_id] = f"Unsupported arguments type for tool {name!r}: {type(raw_args).__name__}"

        records.append(ToolCallRecord(tool_call_id=tc_id, name=name, arguments=parsed_args))
        normalized_raw.append(
            {
                "id": tc_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_args_str},
            }
        )

    return records, parse_errors, normalized_raw


async def _await_llm_with_cancel(
    coro: Any,
    *,
    timeout_secs: float,
    cancel_event: asyncio.Event | None,
) -> tuple[Any | None, str | None]:
    llm_task: asyncio.Task[Any] = asyncio.create_task(coro)
    cancel_task: asyncio.Task[bool] | None = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )
    wait_set: set[asyncio.Task[Any]] = {llm_task}
    if cancel_task is not None:
        wait_set.add(cancel_task)

    try:
        done, pending = await asyncio.wait(
            wait_set,
            timeout=timeout_secs,
            return_when=asyncio.FIRST_COMPLETED,
        )
    except BaseException:
        for task_item in wait_set:
            if not task_item.done():
                task_item.cancel()
                with contextlib.suppress(BaseException):
                    await task_item
        raise

    if cancel_task is not None and cancel_task in done:
        for task_item in pending:
            task_item.cancel()
            with contextlib.suppress(BaseException):
                await task_item
        return None, "cancelled"

    if llm_task not in done:
        for task_item in pending:
            task_item.cancel()
            with contextlib.suppress(BaseException):
                await task_item
        return None, "timeout"

    if cancel_task is not None and not cancel_task.done():
        cancel_task.cancel()
        with contextlib.suppress(BaseException):
            await cancel_task

    return await llm_task, None


def _serialize_tool_result(tr: ToolResult, *, max_chars: int) -> str:
    if tr.ok:
        raw = tr.output
    else:
        payload: dict[str, Any] = {"ok": False, "error": tr.error or "Tool execution failed"}
        if tr.output:
            payload["output"] = tr.output
        raw = json.dumps(payload, ensure_ascii=False)
    redacted = redact_secrets(raw)
    bounded, _ = truncate_head_tail(redacted, max_chars=max_chars)
    return bounded


class NativeCodingBackend:
    """In-process native LLM coding loop backed by OrionXn HybridInferenceEngine."""

    kind: BackendKind = BackendKind.NATIVE

    def __init__(self, inference_client: Any | None = None) -> None:
        self.inference_client = inference_client

    async def is_available(self) -> tuple[bool, str]:
        if self.inference_client is not None:
            return True, "native HybridInferenceEngine"
        if "coding_harness.llm" in sys.modules or "inference" in sys.modules:
            return True, "native HybridInferenceEngine"
        spec = await asyncio.to_thread(importlib.util.find_spec, "coding_harness.llm")
        if spec is not None:
            return True, "native HybridInferenceEngine"
        return False, "inference module is not importable"

    async def _collect_workspace_changes(
        self,
        workdir: Path,
        touched_files: set[str],
    ) -> tuple[list[str], str]:
        has_git = await asyncio.to_thread(lambda: (workdir / ".git").exists())
        if has_git:
            changed = await get_changed_files(workdir)
            diff_text, _ = await get_diff(workdir)
            return changed, diff_text
        visible = sorted(p for p in touched_files if not is_protected_path(Path(p)))
        return visible, ""

    async def _dispatch_standard_tool(
        self,
        tc: ToolCallRecord,
        *,
        workdir: Path,
        task: HarnessTask,
        touched_files: set[str],
        cancel_event: asyncio.Event | None,
        cmd_timeout_secs: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        args = tc.arguments
        name = tc.name

        if name == "read_hashlines":
            rel_path = args.get("rel_path")
            if not isinstance(rel_path, str):
                return {"ok": False, "error": "read_hashlines requires string 'rel_path'"}, False
            start_line = args.get("start_line", 1)
            max_lines = args.get("max_lines", 200)
            res = await read_hashlines(workdir, rel_path, start_line=start_line, max_lines=max_lines)
            return res, False

        if name == "edit_hashlines":
            rel_path = args.get("rel_path")
            edits = args.get("edits")
            if not isinstance(rel_path, str):
                return {"ok": False, "error": "edit_hashlines requires string 'rel_path'"}, False
            if not isinstance(edits, list):
                return {"ok": False, "error": "edit_hashlines requires list 'edits'"}, False
            res = await edit_hashlines(workdir, rel_path, edits, readonly_paths=task.readonly_paths)
            if res.get("ok") and isinstance(res.get("path"), str):
                touched_files.add(res["path"])
            return res, bool(res.get("ok"))

        if name == "create_file":
            rel_path = args.get("rel_path")
            content = args.get("content")
            overwrite = args.get("overwrite", False)
            if not isinstance(rel_path, str):
                return {"ok": False, "error": "create_file requires string 'rel_path'"}, False
            if not isinstance(content, str):
                return {"ok": False, "error": "create_file requires string 'content'"}, False
            res = await create_file(
                workdir,
                rel_path,
                content,
                overwrite=bool(overwrite),
                readonly_paths=task.readonly_paths,
            )
            if res.get("ok") and isinstance(res.get("path"), str):
                touched_files.add(res["path"])
            return res, bool(res.get("ok"))

        if name == "apply_unified_diff":
            diff_text = args.get("diff_text")
            if not isinstance(diff_text, str):
                return {"ok": False, "error": "apply_unified_diff requires string 'diff_text'"}, False
            res = await apply_unified_diff(workdir, diff_text, readonly_paths=task.readonly_paths)
            if res.get("ok"):
                for item in res.get("files_modified") or []:
                    if isinstance(item, str):
                        touched_files.add(item)
            return res, bool(res.get("ok"))

        if name == "list_files":
            pattern = args.get("pattern")
            if pattern is not None and not isinstance(pattern, str):
                return {"ok": False, "error": "list_files 'pattern' must be a string"}, False
            max_results = args.get("max_results", 500)
            res = await list_files(workdir, pattern=pattern, max_results=max_results)
            return res, False

        if name == "search_grep":
            query = args.get("query")
            if not isinstance(query, str):
                return {"ok": False, "error": "search_grep requires string 'query'"}, False
            glob_pat = args.get("glob")
            if glob_pat is not None and not isinstance(glob_pat, str):
                return {"ok": False, "error": "search_grep 'glob' must be a string"}, False
            res = await search_grep(
                workdir,
                query,
                glob=glob_pat,
                regex=bool(args.get("regex", False)),
                case_sensitive=bool(args.get("case_sensitive", True)),
                max_matches=args.get("max_matches", 100),
            )
            return res, False

        if name == "git_status":
            status = await get_status(workdir)
            return {"ok": True, **status}, False

        if name == "git_diff":
            base_ref = args.get("base_ref")
            if base_ref is not None and not isinstance(base_ref, str):
                return {"ok": False, "error": "git_diff 'base_ref' must be a string"}, False
            diff_text, truncated = await get_diff(workdir, base_ref=base_ref, max_chars=task.config.max_output_chars)
            return {"ok": True, "diff": diff_text, "truncated": truncated}, False

        if name == "run_tests":
            command = args.get("command")
            py_exe = await asyncio.to_thread(resolve_python_executable, workdir)
            effective_timeout = (
                float(cmd_timeout_secs) if cmd_timeout_secs is not None else float(task.config.cmd_timeout_secs)
            )
            if command is not None:
                if (
                    isinstance(command, str | bytes)
                    or not isinstance(command, list)
                    or not command
                    or not all(isinstance(arg, str) for arg in command)
                ):
                    return {
                        "ok": False,
                        "error": "run_tests 'command' must be a non-empty list of argv strings, not a shell string",
                    }, False
                validate_agent_test_argv(command)
                rewritten = _rewrite_command_python(command, py_exe)
                res = await run_worktree_cmd(
                    workdir,
                    rewritten,
                    timeout=effective_timeout,
                    max_output_chars=task.config.max_output_chars,
                    cancel_event=cancel_event,
                )
                return res, False

            changed, _ = await self._collect_workspace_changes(workdir, touched_files)
            checks = await check_pytest(
                workdir,
                test_commands=task.test_commands,
                changed_files=changed,
                timeout=effective_timeout,
                cancel_event=cancel_event,
            )
            all_ok = all(chk.passed for chk in checks)
            return {
                "ok": all_ok,
                "checks": [
                    {
                        "name": chk.name,
                        "passed": chk.passed,
                        "returncode": chk.returncode,
                        "summary": chk.summary,
                        "details": chk.details,
                    }
                    for chk in checks
                ],
            }, False

        return {"ok": False, "error": f"Unknown coding tool: {name!r}"}, False

    async def _run_bounded_tool(
        self,
        tc: ToolCallRecord,
        *,
        parse_error: str | None,
        workdir: Path,
        task: HarnessTask,
        touched_files: set[str],
        cancel_event: asyncio.Event | None,
        remaining_run_secs: float | None = None,
    ) -> tuple[ToolResult, bool]:
        started_ms = time.monotonic() * 1000.0
        if parse_error is not None:
            return (
                ToolResult(
                    tool_call_id=tc.tool_call_id,
                    name=tc.name,
                    ok=False,
                    output="",
                    error=redact_secrets(parse_error),
                    duration_ms=(time.monotonic() * 1000.0) - started_ms,
                ),
                False,
            )

        base_timeout = (
            float(task.config.cmd_timeout_secs) if tc.name == "run_tests" else float(task.config.tool_timeout_secs)
        )
        effective_timeout = (
            min(base_timeout, max(0.05, float(remaining_run_secs))) if remaining_run_secs is not None else base_timeout
        )

        try:
            raw_res, modified = await asyncio.wait_for(
                self._dispatch_standard_tool(
                    tc,
                    workdir=workdir,
                    task=task,
                    touched_files=touched_files,
                    cancel_event=cancel_event,
                    cmd_timeout_secs=effective_timeout if tc.name == "run_tests" else None,
                ),
                timeout=effective_timeout,
            )
        except asyncio.TimeoutError:
            return (
                ToolResult(
                    tool_call_id=tc.tool_call_id,
                    name=tc.name,
                    ok=False,
                    output="",
                    error=f"Tool {tc.name!r} timed out after {effective_timeout}s",
                    duration_ms=(time.monotonic() * 1000.0) - started_ms,
                ),
                False,
            )
        except SecurityViolationError as exc:
            return (
                ToolResult(
                    tool_call_id=tc.tool_call_id,
                    name=tc.name,
                    ok=False,
                    output="",
                    error=redact_secrets(f"SecurityViolationError: {exc}"),
                    duration_ms=(time.monotonic() * 1000.0) - started_ms,
                ),
                False,
            )
        except Exception as exc:
            return (
                ToolResult(
                    tool_call_id=tc.tool_call_id,
                    name=tc.name,
                    ok=False,
                    output="",
                    error=redact_secrets(f"{type(exc).__name__}: {exc}"),
                    duration_ms=(time.monotonic() * 1000.0) - started_ms,
                ),
                False,
            )

        elapsed_ms = (time.monotonic() * 1000.0) - started_ms
        ok = bool(raw_res.get("ok", True))
        err = str(raw_res["error"]) if (not ok and raw_res.get("error")) else None
        raw_json = redact_secrets(json.dumps(raw_res, ensure_ascii=False, default=str))
        bounded_out, was_trunc = truncate_head_tail(raw_json, max_chars=task.config.max_output_chars)
        return (
            ToolResult(
                tool_call_id=tc.tool_call_id,
                name=tc.name,
                ok=ok,
                output=bounded_out,
                error=redact_secrets(err) if err is not None else None,
                duration_ms=elapsed_ms,
                truncated=was_trunc or bool(raw_res.get("truncated", False)),
            ),
            modified,
        )

    async def execute(
        self,
        task: HarnessTask,
        workdir: Path,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        """Run the bounded native tool-calling coding loop inside `workdir`."""
        require_level_zero(task.permission_level)
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        deadline = started_at + float(task.config.run_timeout_secs)
        events_count = 0

        async def _emit(kind: EventKind, step: int, message: str, payload: dict[str, Any] | None = None) -> None:
            nonlocal events_count
            events_count += 1
            await _emit_event(
                on_event,
                HarnessEvent(kind=kind, step=step, message=message, payload=payload or {}),
            )

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        if isinstance(task.config.forced_provider, str) and task.config.forced_provider.strip().lower() == "local":
            err = (
                "forced_provider='local' is not supported by NativeCodingBackend "
                "(inference.py strips tools on local); use 'omniroute', 'claude', or None."
            )
            await _emit(EventKind.ERROR, 0, err)
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=self.kind,
                error=err,
                events_count=events_count,
                duration_secs=max(0.0, loop.time() - started_at),
            )

        if _is_cancelled():
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.ABORTED,
                backend=self.kind,
                error="Aborted before start: cancel_event already set",
                events_count=events_count,
                duration_secs=max(0.0, loop.time() - started_at),
            )

        client = self.inference_client
        if client is None:
            from coding_harness.llm import engine as default_engine

            client = default_engine

        workdir_resolved = await asyncio.to_thread(lambda: Path(workdir).resolve())
        messages = build_initial_messages(task, workdir_resolved.name or str(workdir_resolved))

        prev_sig: str | None = None
        consecutive_same_sig = 0
        error_sig_counts: dict[str, int] = {}
        touched_files: set[str] = set()
        edits_made = False
        iterations_used = 0
        last_verification: VerificationReport | None = None

        for step in range(1, task.config.max_iterations + 1):
            if _is_cancelled():
                await _emit(
                    EventKind.STATUS_CHANGE,
                    step,
                    "Native coding loop aborted by cancel_event",
                    {"status": JobStatus.ABORTED.value},
                )
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=self.kind,
                    changed_files=sorted(touched_files),
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error="Aborted by cancel_event",
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            remaining = deadline - loop.time()
            if remaining <= 0:
                err = f"Native coding loop timed out after {task.config.run_timeout_secs}s"
                await _emit(EventKind.ERROR, step, err)
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.kind,
                    changed_files=sorted(touched_files),
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error=err,
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            iterations_used = step
            await _emit(EventKind.STEP_START, step, f"Starting iteration {step}/{task.config.max_iterations}")

            compacted = compact_messages(messages)
            turn_tools = None if step == task.config.max_iterations else CODING_TOOLS_SCHEMA

            try:
                response, stop_reason = await _await_llm_with_cancel(
                    client.chat_completion(
                        compacted,
                        tools=turn_tools,
                        forced_provider=task.config.forced_provider,
                    ),
                    timeout_secs=remaining,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                err = redact_secrets(f"LLM completion failed at step {step}: {type(exc).__name__}: {exc}")
                await _emit(EventKind.ERROR, step, err)
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.kind,
                    changed_files=sorted(touched_files),
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error=err,
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            if stop_reason == "cancelled":
                await _emit(
                    EventKind.STATUS_CHANGE,
                    step,
                    "Native coding loop aborted during LLM call",
                    {"status": JobStatus.ABORTED.value},
                )
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=self.kind,
                    changed_files=sorted(touched_files),
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error="Aborted by cancel_event",
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            if stop_reason == "timeout":
                err = f"Native coding loop timed out after {task.config.run_timeout_secs}s during LLM call"
                await _emit(EventKind.ERROR, step, err)
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.kind,
                    changed_files=sorted(touched_files),
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error=err,
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            choices = response.get("choices") if isinstance(response, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                provider_err = response.get("error") if isinstance(response, dict) else None
                if provider_err is not None:
                    if isinstance(provider_err, dict):
                        detail = str(
                            provider_err.get("message") or json.dumps(provider_err, ensure_ascii=False, default=str)
                        )
                    else:
                        detail = str(provider_err)
                    err = redact_secrets(f"LLM response error at step {step}: {detail}")
                else:
                    err = f"Malformed LLM response without valid choices at step {step}"
                await _emit(EventKind.ERROR, step, err)
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.FAILED,
                    backend=self.kind,
                    changed_files=sorted(touched_files),
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error=err,
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            message_obj = choices[0].get("message")
            if not isinstance(message_obj, dict):
                message_obj = {}

            raw_content = message_obj.get("content")
            if isinstance(raw_content, str) and raw_content:
                stripped = strip_split_markers(raw_content)
                clean_content, thoughts = extract_thoughts(stripped)
                for thought in thoughts:
                    await _emit(EventKind.THOUGHT, step, thought, {"source": "tag"})
            else:
                clean_content = ""

            extra_reasoning = message_obj.get("reasoning_content") or message_obj.get("reasoning")
            if isinstance(extra_reasoning, str) and extra_reasoning.strip():
                await _emit(EventKind.THOUGHT, step, extra_reasoning.strip(), {"source": "reasoning_field"})

            raw_tool_calls = message_obj.get("tool_calls") or []
            if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
                changed_files, diff_text = await self._collect_workspace_changes(workdir_resolved, touched_files)
                if task.config.run_verifier and (
                    edits_made or changed_files or task.test_commands or task.locked_file_hashes
                ):
                    report = await verify_worktree(
                        workdir_resolved,
                        changed_files,
                        task=task,
                        config=task.config,
                        diff_text=diff_text,
                        cancel_event=cancel_event,
                    )
                    last_verification = report
                    await _emit(
                        EventKind.VERIFY_RESULT,
                        step,
                        f"Verification {'passed' if report.passed else 'failed'} (jd={report.judgment_day_verdict})",
                        {
                            "passed": report.passed,
                            "error_signature": report.error_signature,
                            "judgment_day_verdict": report.judgment_day_verdict,
                            "checks": [
                                {"name": c.name, "passed": c.passed, "summary": c.summary} for c in report.checks
                            ],
                        },
                    )
                    if _is_cancelled():
                        return HarnessRunResult(
                            task_id=task.task_id,
                            status=JobStatus.ABORTED,
                            backend=self.kind,
                            changed_files=changed_files,
                            diff=diff_text,
                            iterations_used=iterations_used,
                            verification=report,
                            error="Aborted by cancel_event",
                            events_count=events_count,
                            duration_secs=max(0.0, loop.time() - started_at),
                        )

                    if not report.passed:
                        err_sig = report.error_signature or "verify_failed"
                        error_sig_counts[err_sig] = error_sig_counts.get(err_sig, 0) + 1
                        if error_sig_counts[err_sig] >= task.config.max_same_error_retries:
                            err = f"Repeated verification failure (error_signature={err_sig})"
                            await _emit(EventKind.ERROR, step, err)
                            summary_out, _ = truncate_head_tail(
                                redact_secrets(clean_content),
                                max_chars=task.config.max_output_chars,
                            )
                            return HarnessRunResult(
                                task_id=task.task_id,
                                status=JobStatus.DOOM_LOOP,
                                backend=self.kind,
                                summary=summary_out,
                                diff=diff_text,
                                changed_files=changed_files,
                                iterations_used=iterations_used,
                                verification=report,
                                error=err,
                                events_count=events_count,
                                duration_secs=max(0.0, loop.time() - started_at),
                            )

                        if step < task.config.max_iterations:
                            messages.append({"role": "assistant", "content": clean_content})
                            messages.append({"role": "user", "content": _format_failed_verification(report)})
                            continue

                        err = f"Final verification failed after {iterations_used} iteration(s)"
                        await _emit(EventKind.ERROR, step, err)
                        summary_out, _ = truncate_head_tail(
                            redact_secrets(clean_content),
                            max_chars=task.config.max_output_chars,
                        )
                        return HarnessRunResult(
                            task_id=task.task_id,
                            status=JobStatus.FAILED,
                            backend=self.kind,
                            summary=summary_out,
                            diff=diff_text,
                            changed_files=changed_files,
                            iterations_used=iterations_used,
                            verification=report,
                            error=err,
                            events_count=events_count,
                            duration_secs=max(0.0, loop.time() - started_at),
                        )

                final_summary, _ = truncate_head_tail(
                    redact_secrets(clean_content),
                    max_chars=task.config.max_output_chars,
                )
                await _emit(
                    EventKind.DONE,
                    step,
                    final_summary or "Native coding task completed",
                    {"iterations_used": iterations_used},
                )
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.COMPLETED,
                    backend=self.kind,
                    summary=final_summary,
                    diff=diff_text,
                    changed_files=changed_files,
                    iterations_used=iterations_used,
                    verification=last_verification,
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            parsed_calls, parse_errors, normalized_raw = _parse_tool_calls(raw_tool_calls, step)
            sig = fingerprint_tool_calls(parsed_calls)
            if sig == prev_sig:
                consecutive_same_sig += 1
            else:
                prev_sig = sig
                consecutive_same_sig = 1

            if consecutive_same_sig >= task.config.max_doom_repeats:
                err = f"Doom loop detected: identical tool-call signature {sig} repeated {consecutive_same_sig} times"
                await _emit(EventKind.ERROR, step, err, {"signature": sig, "repeats": consecutive_same_sig})
                changed_files, diff_text = await self._collect_workspace_changes(workdir_resolved, touched_files)
                return HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.DOOM_LOOP,
                    backend=self.kind,
                    diff=diff_text,
                    changed_files=changed_files,
                    iterations_used=iterations_used,
                    verification=last_verification,
                    error=err,
                    events_count=events_count,
                    duration_secs=max(0.0, loop.time() - started_at),
                )

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": clean_content if clean_content else None,
                "tool_calls": normalized_raw,
            }
            messages.append(assistant_msg)

            all_read_only = all(
                tc.name in READ_ONLY_TOOLS and tc.tool_call_id not in parse_errors for tc in parsed_calls
            )
            if all_read_only:
                if _is_cancelled():
                    return HarnessRunResult(
                        task_id=task.task_id,
                        status=JobStatus.ABORTED,
                        backend=self.kind,
                        changed_files=sorted(touched_files),
                        iterations_used=iterations_used,
                        verification=last_verification,
                        error="Aborted by cancel_event before read-only tool batch",
                        events_count=events_count,
                        duration_secs=max(0.0, loop.time() - started_at),
                    )
                for tc in parsed_calls:
                    await _emit(
                        EventKind.TOOL_CALL,
                        step,
                        tc.name,
                        {"tool_call_id": tc.tool_call_id, "name": tc.name, "arguments": tc.arguments},
                    )
                batch_results = await asyncio.gather(
                    *(
                        self._run_bounded_tool(
                            tc,
                            parse_error=parse_errors.get(tc.tool_call_id),
                            workdir=workdir_resolved,
                            task=task,
                            touched_files=touched_files,
                            cancel_event=cancel_event,
                            remaining_run_secs=deadline - loop.time(),
                        )
                        for tc in parsed_calls
                    )
                )
                for _tc, (tr, _mod) in zip(parsed_calls, batch_results):
                    await _emit(
                        EventKind.TOOL_RESULT,
                        step,
                        tr.output if tr.ok else (tr.error or "Tool failed"),
                        {
                            "tool_call_id": tr.tool_call_id,
                            "name": tr.name,
                            "ok": tr.ok,
                            "error": tr.error,
                            "duration_ms": tr.duration_ms,
                        },
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.tool_call_id,
                            "name": tr.name,
                            "content": _serialize_tool_result(tr, max_chars=task.config.max_output_chars),
                        }
                    )
                continue

            for tc in parsed_calls:
                if _is_cancelled():
                    return HarnessRunResult(
                        task_id=task.task_id,
                        status=JobStatus.ABORTED,
                        backend=self.kind,
                        changed_files=sorted(touched_files),
                        iterations_used=iterations_used,
                        verification=last_verification,
                        error="Aborted by cancel_event before tool dispatch",
                        events_count=events_count,
                        duration_secs=max(0.0, loop.time() - started_at),
                    )

                await _emit(
                    EventKind.TOOL_CALL,
                    step,
                    tc.name,
                    {"tool_call_id": tc.tool_call_id, "name": tc.name, "arguments": tc.arguments},
                )

                if tc.name == "finish_task" and tc.tool_call_id not in parse_errors:
                    raw_summary = tc.arguments.get("summary")
                    summary_text = str(raw_summary).strip() if raw_summary is not None else ""
                    if not summary_text:
                        summary_text = clean_content or "Task finished"
                    summary_bounded, _ = truncate_head_tail(
                        redact_secrets(summary_text),
                        max_chars=task.config.max_output_chars,
                    )

                    changed_files, diff_text = await self._collect_workspace_changes(workdir_resolved, touched_files)
                    if task.config.run_verifier:
                        report = await verify_worktree(
                            workdir_resolved,
                            changed_files,
                            task=task,
                            config=task.config,
                            diff_text=diff_text,
                            cancel_event=cancel_event,
                        )
                        last_verification = report
                        await _emit(
                            EventKind.VERIFY_RESULT,
                            step,
                            f"Verification {'passed' if report.passed else 'failed'} (jd={report.judgment_day_verdict})",
                            {
                                "passed": report.passed,
                                "error_signature": report.error_signature,
                                "judgment_day_verdict": report.judgment_day_verdict,
                                "checks": [
                                    {"name": c.name, "passed": c.passed, "summary": c.summary} for c in report.checks
                                ],
                            },
                        )
                        if _is_cancelled():
                            return HarnessRunResult(
                                task_id=task.task_id,
                                status=JobStatus.ABORTED,
                                backend=self.kind,
                                summary=summary_bounded,
                                diff=diff_text,
                                changed_files=changed_files,
                                iterations_used=iterations_used,
                                verification=report,
                                error="Aborted by cancel_event during verification",
                                events_count=events_count,
                                duration_secs=max(0.0, loop.time() - started_at),
                            )

                        if report.passed:
                            ok_payload = json.dumps({"ok": True, "verified": True, "summary": summary_bounded})
                            await _emit(
                                EventKind.TOOL_RESULT,
                                step,
                                ok_payload,
                                {"tool_call_id": tc.tool_call_id, "name": tc.name, "ok": True},
                            )
                            await _emit(
                                EventKind.DONE,
                                step,
                                summary_bounded,
                                {"iterations_used": iterations_used},
                            )
                            return HarnessRunResult(
                                task_id=task.task_id,
                                status=JobStatus.COMPLETED,
                                backend=self.kind,
                                summary=summary_bounded,
                                diff=diff_text,
                                changed_files=changed_files,
                                iterations_used=iterations_used,
                                verification=report,
                                events_count=events_count,
                                duration_secs=max(0.0, loop.time() - started_at),
                            )

                        err_sig = report.error_signature or "verify_failed"
                        error_sig_counts[err_sig] = error_sig_counts.get(err_sig, 0) + 1
                        failure_msg = _format_failed_verification(report)
                        tr = ToolResult(
                            tool_call_id=tc.tool_call_id,
                            name=tc.name,
                            ok=False,
                            output=failure_msg,
                            error=f"Verification failed (error_signature={err_sig})",
                        )
                        await _emit(
                            EventKind.TOOL_RESULT,
                            step,
                            failure_msg,
                            {
                                "tool_call_id": tr.tool_call_id,
                                "name": tr.name,
                                "ok": False,
                                "error": tr.error,
                            },
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tr.tool_call_id,
                                "name": tr.name,
                                "content": _serialize_tool_result(tr, max_chars=task.config.max_output_chars),
                            }
                        )
                        if error_sig_counts[err_sig] >= task.config.max_same_error_retries:
                            err = f"Repeated verification failure (error_signature={err_sig})"
                            await _emit(EventKind.ERROR, step, err)
                            return HarnessRunResult(
                                task_id=task.task_id,
                                status=JobStatus.DOOM_LOOP,
                                backend=self.kind,
                                summary=summary_bounded,
                                diff=diff_text,
                                changed_files=changed_files,
                                iterations_used=iterations_used,
                                verification=report,
                                error=err,
                                events_count=events_count,
                                duration_secs=max(0.0, loop.time() - started_at),
                            )
                        continue

                    ok_payload = json.dumps({"ok": True, "verified": False, "summary": summary_bounded})
                    await _emit(
                        EventKind.TOOL_RESULT,
                        step,
                        ok_payload,
                        {"tool_call_id": tc.tool_call_id, "name": tc.name, "ok": True},
                    )
                    await _emit(
                        EventKind.DONE,
                        step,
                        summary_bounded,
                        {"iterations_used": iterations_used},
                    )
                    return HarnessRunResult(
                        task_id=task.task_id,
                        status=JobStatus.COMPLETED,
                        backend=self.kind,
                        summary=summary_bounded,
                        diff=diff_text,
                        changed_files=changed_files,
                        iterations_used=iterations_used,
                        verification=None,
                        events_count=events_count,
                        duration_secs=max(0.0, loop.time() - started_at),
                    )

                tr, modified = await self._run_bounded_tool(
                    tc,
                    parse_error=parse_errors.get(tc.tool_call_id),
                    workdir=workdir_resolved,
                    task=task,
                    touched_files=touched_files,
                    cancel_event=cancel_event,
                    remaining_run_secs=deadline - loop.time(),
                )
                if modified:
                    edits_made = True
                await _emit(
                    EventKind.TOOL_RESULT,
                    step,
                    tr.output if tr.ok else (tr.error or "Tool failed"),
                    {
                        "tool_call_id": tr.tool_call_id,
                        "name": tr.name,
                        "ok": tr.ok,
                        "error": tr.error,
                        "duration_ms": tr.duration_ms,
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.tool_call_id,
                        "name": tr.name,
                        "content": _serialize_tool_result(tr, max_chars=task.config.max_output_chars),
                    }
                )

        changed_files, diff_text = await self._collect_workspace_changes(workdir_resolved, touched_files)
        err = f"Exceeded max_iterations ({task.config.max_iterations}) without finishing"
        await _emit(EventKind.ERROR, iterations_used, err)
        return HarnessRunResult(
            task_id=task.task_id,
            status=JobStatus.FAILED,
            backend=self.kind,
            diff=diff_text,
            changed_files=changed_files,
            iterations_used=iterations_used,
            verification=last_verification,
            error=err,
            events_count=events_count,
            duration_secs=max(0.0, loop.time() - started_at),
        )


register_backend(BackendKind.NATIVE, NativeCodingBackend)

__all__ = [
    "CODING_TOOLS_SCHEMA",
    "READ_ONLY_TOOLS",
    "NativeCodingBackend",
]
