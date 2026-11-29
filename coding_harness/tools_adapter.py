"""Runtime adapters, shared worker lifecycle, and strict Level-0 Orion tool wrappers."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import (
    BackendKind,
    HarnessConfig,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
)
from .loop import CodingHarnessWorker, NotifyCallback, _redact_nested
from .safety import (
    SecurityViolationError,
    _is_lethal_command_text,
    redact_secrets,
    require_level_zero,
    validate_shell_argv,
)

_SHARED_CODING_WORKER: CodingHarnessWorker | None = None


def get_shared_coding_worker(
    notify_fn: NotifyCallback | None = None,
    approval_gate: Callable[[str, str, str], Awaitable[bool]] | None = None,
) -> CodingHarnessWorker:
    """Return the lazily initialized process-wide CodingHarnessWorker singleton."""
    global _SHARED_CODING_WORKER
    if _SHARED_CODING_WORKER is None:
        _SHARED_CODING_WORKER = CodingHarnessWorker(notify_fn=notify_fn, approval_gate=approval_gate)
    else:
        if notify_fn is not None:
            if _SHARED_CODING_WORKER.notify_fn is None:
                _SHARED_CODING_WORKER.notify_fn = notify_fn
            elif _SHARED_CODING_WORKER.notify_fn != notify_fn:
                old_notify = _SHARED_CODING_WORKER.notify_fn

                async def _chained_notify(event_name: str, payload: dict[str, Any]) -> None:
                    import inspect

                    res1 = old_notify(event_name, payload)
                    if inspect.isawaitable(res1):
                        await res1
                    res2 = notify_fn(event_name, payload)
                    if inspect.isawaitable(res2):
                        await res2

                _SHARED_CODING_WORKER.notify_fn = _chained_notify
        if approval_gate is not None:
            _SHARED_CODING_WORKER.approval_gate = approval_gate
            if hasattr(_SHARED_CODING_WORKER, "runner") and _SHARED_CODING_WORKER.runner is not None:
                _SHARED_CODING_WORKER.runner.approval_gate = approval_gate
    return _SHARED_CODING_WORKER


def set_shared_coding_worker(worker: CodingHarnessWorker | None) -> None:
    """Replace or clear the shared CodingHarnessWorker singleton (primarily for tests)."""
    global _SHARED_CODING_WORKER
    _SHARED_CODING_WORKER = worker


def _parse_backend(backend: str | BackendKind) -> BackendKind:
    """Parse and validate a backend identifier into a BackendKind enum."""
    if isinstance(backend, BackendKind):
        return backend
    if not isinstance(backend, str):
        raise ValueError(f"Unsupported backend type {type(backend).__name__}; expected str or BackendKind")
    normalized = backend.strip().lower()
    if not normalized:
        raise ValueError("Backend cannot be empty; expected one of: native, opencode, pi, claude_code")
    try:
        return BackendKind(normalized)
    except ValueError as exc:
        valid = ", ".join(kind.value for kind in BackendKind)
        raise ValueError(f"Invalid coding backend {backend!r}; expected one of: {valid}") from exc


def _resolve_default_repo_path(repo_path: str | None) -> str:
    """Resolve explicit repo_path or fall back to the OrionXn repository root."""
    if repo_path is not None:
        if not isinstance(repo_path, str):
            raise ValueError(f"repo_path must be a string (got {type(repo_path).__name__})")
        if "\x00" in repo_path:
            raise SecurityViolationError("repo_path contains NUL byte")
        stripped = repo_path.strip()
        if stripped:
            return str(Path(stripped))
    return str(Path(__file__).resolve().parent.parent)


def validate_coding_goal(goal: Any) -> str:
    """Validate a coding goal is non-empty and free of lethal command patterns."""
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("goal must be a non-empty string")
    if "\x00" in goal:
        raise SecurityViolationError("goal contains NUL byte")
    if _is_lethal_command_text(goal):
        raise SecurityViolationError("SOLICITUD RECHAZADA: goal blocked by lethal-command guardrail")
    return goal.strip()


def _validate_target_files(target_files: Sequence[str] | None) -> list[str]:
    if target_files is None:
        return []
    if isinstance(target_files, str | bytes | bytearray) or not isinstance(target_files, Sequence):
        raise ValueError("target_files must be a list of file path strings")
    cleaned: list[str] = []
    for idx, item in enumerate(target_files):
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise ValueError(f"target_files[{idx}] must be a valid non-empty path string")
        cleaned.append(item.strip())
    return cleaned


def _validate_test_commands(test_commands: Sequence[Sequence[str]] | None) -> list[list[str]]:
    if test_commands is None:
        return []
    if isinstance(test_commands, str | bytes | bytearray) or not isinstance(test_commands, Sequence):
        raise ValueError("test_commands must be a list of argv lists")
    validated: list[list[str]] = []
    for idx, cmd in enumerate(test_commands):
        if isinstance(cmd, str | bytes | bytearray) or not isinstance(cmd, Sequence):
            raise ValueError(f"test_commands[{idx}] must be a non-empty list[str] argv sequence")
        validated.append(validate_shell_argv(list(cmd)))
    return validated


def validate_base_ref(base_ref: Any) -> str:
    """Validate base_ref upfront against empty, whitespace, control-char, or option-injection values."""
    if not isinstance(base_ref, str) or not base_ref.strip():
        raise SecurityViolationError("base_ref must be a non-empty string")
    if "\x00" in base_ref or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in base_ref):
        raise SecurityViolationError(f"base_ref contains invalid whitespace or control characters: {base_ref!r}")
    if base_ref.startswith("-"):
        raise SecurityViolationError(f"base_ref cannot start with '-' (got {base_ref!r})")
    return base_ref


def validate_model_override(model_override: Any) -> str | None:
    """Validate optional model_override against leading '-', whitespace, and control characters."""
    if model_override is None:
        return None
    if not isinstance(model_override, str) or not model_override.strip():
        raise ValueError("model_override must be a non-empty string when provided")
    clean = model_override.strip()
    if clean.startswith("-"):
        raise SecurityViolationError(f"model_override cannot start with '-' (got {clean!r})")
    if "\x00" in clean or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in clean):
        raise SecurityViolationError(f"model_override contains invalid whitespace or control characters: {clean!r}")
    return clean


def _validate_bool_flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {value!r})")
    return value


def build_harness_task(
    *,
    goal: str,
    repo_path: str | None = None,
    backend: str | BackendKind = "native",
    base_ref: str = "HEAD",
    target_files: Sequence[str] | None = None,
    test_commands: Sequence[Sequence[str]] | None = None,
    auto_commit: bool = False,
    model_override: str | None = None,
    permission_level: int = 0,
    requester_id: int = 0,
    use_worktree: bool = True,
    run_verifier: bool = True,
    run_mutation_gate: bool = True,
    run_adversarial_judge: bool = True,
    strict_static_judge: bool = False,
    run_ai_review: bool = False,
) -> HarnessTask:
    """Validate inputs and permissions strictly and build an immutable-ready HarnessTask."""
    require_level_zero(permission_level)
    if isinstance(requester_id, bool) or not isinstance(requester_id, int):
        raise ValueError(f"requester_id must be an int (got {requester_id!r})")
    _validate_bool_flag("auto_commit", auto_commit)
    _validate_bool_flag("use_worktree", use_worktree)
    _validate_bool_flag("run_verifier", run_verifier)
    _validate_bool_flag("run_mutation_gate", run_mutation_gate)
    _validate_bool_flag("run_adversarial_judge", run_adversarial_judge)
    _validate_bool_flag("strict_static_judge", strict_static_judge)
    _validate_bool_flag("run_ai_review", run_ai_review)

    clean_base_ref = validate_base_ref(base_ref)
    clean_model = validate_model_override(model_override)

    clean_goal = validate_coding_goal(goal)
    backend_kind = _parse_backend(backend)
    resolved_repo = _resolve_default_repo_path(repo_path)
    cleaned_targets = _validate_target_files(target_files)
    cleaned_cmds = _validate_test_commands(test_commands)

    cfg = HarnessConfig(
        backend=backend_kind,
        model_override=clean_model,
        use_worktree=use_worktree,
        auto_commit=auto_commit,
        run_verifier=run_verifier,
        run_ai_review=run_ai_review,
        run_mutation_gate=run_mutation_gate,
        run_adversarial_judge=run_adversarial_judge,
        strict_static_judge=strict_static_judge,
    )
    return HarnessTask(
        goal=clean_goal,
        repo_path=resolved_repo,
        base_ref=clean_base_ref,
        target_files=cleaned_targets,
        test_commands=cleaned_cmds,
        permission_level=0,
        requester_id=requester_id,
        config=cfg,
    )


def format_job_status_dict(status_data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a concise, secret-redacted job status dictionary."""
    raw_checkpoints = status_data.get("checkpoints") or []
    redacted_checkpoints = _redact_nested(list(raw_checkpoints)) if isinstance(raw_checkpoints, list) else []
    summary_raw = status_data.get("summary")
    error_raw = status_data.get("error")
    goal_raw = status_data.get("goal")

    return {
        "ok": True,
        "job_id": str(status_data.get("job_id") or ""),
        "status": str(status_data.get("status") or ""),
        "backend": str(status_data.get("backend") or ""),
        "branch_name": status_data.get("branch_name"),
        "goal": redact_secrets(str(goal_raw)) if goal_raw is not None else None,
        "summary": redact_secrets(str(summary_raw)) if summary_raw is not None else None,
        "error": redact_secrets(str(error_raw)) if error_raw is not None else None,
        "commit_sha": status_data.get("commit_sha"),
        "iterations_used": int(status_data.get("iterations_used") or 0),
        "is_active": bool(status_data.get("is_active", False)),
        "checkpoints": redacted_checkpoints,
        "created_at": status_data.get("created_at"),
        "updated_at": status_data.get("updated_at"),
    }


def format_run_result_dict(result: HarnessRunResult) -> dict[str, Any]:
    """Return a concise, secret-redacted summary dictionary for a completed HarnessRunResult."""
    verification_payload: dict[str, Any] | None = None
    if result.verification is not None:
        verification_payload = {
            "passed": result.verification.passed,
            "judgment_day_verdict": result.verification.judgment_day_verdict,
            "error_signature": result.verification.error_signature,
            "checks": [
                {
                    "name": chk.name,
                    "passed": chk.passed,
                    "returncode": chk.returncode,
                    "summary": redact_secrets(chk.summary),
                }
                for chk in result.verification.checks
            ],
        }

    return {
        "ok": result.status == JobStatus.COMPLETED,
        "job_id": result.task_id,
        "status": result.status.value,
        "backend": result.backend.value,
        "branch_name": result.branch_name,
        "changed_files": [redact_secrets(p) for p in result.changed_files],
        "verification": verification_payload,
        "commit_sha": result.commit_sha,
        "iterations_used": result.iterations_used,
        "duration_secs": round(float(result.duration_secs), 3),
        "summary": redact_secrets(result.summary) if result.summary else "",
        "error": redact_secrets(result.error) if result.error else None,
    }


def _denied_json(exc: SecurityViolationError) -> str:
    return json.dumps(
        {"ok": False, "error": f"ACCESO DENEGADO: {redact_secrets(str(exc))}"},
        ensure_ascii=False,
    )


async def tool_start_coding_job(
    goal: str,
    repo_path: str | None = None,
    backend: str = "native",
    base_ref: str = "HEAD",
    target_files: list[str] | None = None,
    test_commands: list[list[str]] | None = None,
    auto_commit: bool = False,
    model_override: str | None = None,
    permission_level: int = 0,
    requester_id: int = 0,
) -> str:
    """Enqueue an asynchronous coding harness job (strict Level 0 only) and return JSON."""
    try:
        require_level_zero(permission_level)
    except SecurityViolationError as exc:
        return _denied_json(exc)

    try:
        task = build_harness_task(
            goal=goal,
            repo_path=repo_path,
            backend=backend,
            base_ref=base_ref,
            target_files=target_files,
            test_commands=test_commands,
            auto_commit=auto_commit,
            model_override=model_override,
            permission_level=permission_level,
            requester_id=requester_id,
            use_worktree=True,
            run_verifier=True,
        )
        worker = get_shared_coding_worker()
        job_id = await worker.start_job(task)
        return json.dumps(
            {
                "ok": True,
                "job_id": job_id,
                "status": JobStatus.QUEUED.value,
                "backend": task.config.backend.value,
            },
            ensure_ascii=False,
        )
    except (ValueError, SecurityViolationError) as exc:
        return json.dumps({"ok": False, "error": redact_secrets(str(exc))}, ensure_ascii=False)


async def tool_get_coding_job_status(job_id: str, permission_level: int = 0) -> str:
    """Return secret-redacted JSON status for a coding harness job (strict Level 0 only)."""
    try:
        require_level_zero(permission_level)
    except SecurityViolationError as exc:
        return _denied_json(exc)

    if not isinstance(job_id, str) or not job_id.strip():
        return json.dumps({"ok": False, "error": "job_id must be a non-empty string"}, ensure_ascii=False)

    clean_id = job_id.strip()
    worker = get_shared_coding_worker()
    status_data = await worker.get_status(clean_id)
    if status_data is None:
        return json.dumps({"ok": False, "error": f"Coding job {clean_id!r} not found"}, ensure_ascii=False)

    return json.dumps(format_job_status_dict(status_data), ensure_ascii=False)


async def tool_abort_coding_job(job_id: str, permission_level: int = 0) -> str:
    """Request abort/cancellation of a queued or running coding harness job (strict Level 0 only)."""
    try:
        require_level_zero(permission_level)
    except SecurityViolationError as exc:
        return _denied_json(exc)

    if not isinstance(job_id, str) or not job_id.strip():
        return json.dumps({"ok": False, "error": "job_id must be a non-empty string"}, ensure_ascii=False)

    clean_id = job_id.strip()
    worker = get_shared_coding_worker()
    aborted = await worker.request_abort(clean_id)
    payload: dict[str, Any] = {
        "ok": aborted,
        "job_id": clean_id,
        "aborted": aborted,
    }
    if not aborted:
        payload["error"] = f"Coding job {clean_id!r} not found or already in terminal state"
    return json.dumps(payload, ensure_ascii=False)


async def tool_run_coding_harness(
    task_description: str,
    working_dir: str | None = None,
    backend: str = "native",
    auto_commit: bool = False,
    permission_level: int = 0,
    requester_id: int = 0,
) -> str:
    """Run a coding harness job synchronously to completion in an isolated worktree (strict Level 0 only)."""
    try:
        require_level_zero(permission_level)
    except SecurityViolationError as exc:
        return json.dumps(
            {
                "ok": False,
                "status": "denied",
                "error": f"ACCESO DENEGADO: {redact_secrets(str(exc))}",
            },
            ensure_ascii=False,
        )

    try:
        task = build_harness_task(
            goal=task_description,
            repo_path=working_dir,
            backend=backend,
            auto_commit=auto_commit,
            permission_level=permission_level,
            requester_id=requester_id,
            use_worktree=True,
            run_verifier=True,
        )
    except (ValueError, SecurityViolationError) as exc:
        return json.dumps(
            {
                "ok": False,
                "status": "rejected",
                "error": redact_secrets(str(exc)),
            },
            ensure_ascii=False,
        )

    worker = get_shared_coding_worker()
    result = await worker.run_job(task)
    return json.dumps(format_run_result_dict(result), ensure_ascii=False)


async def tool_start_idea_pipeline(
    idea: str,
    repo_path: str | None = None,
    tier: int = 2,
    force_full: bool = False,
    permission_level: int = 0,
    enforce_mutation_gate: bool = True,
    enable_adversarial_judge: bool = True,
    strict_static_judge: bool = False,
) -> str:
    """Execute the full autonomous ASDD/ODD pipeline from idea to verified branch (strict Level 0 only)."""
    try:
        require_level_zero(permission_level)
    except SecurityViolationError as exc:
        return json.dumps(
            {
                "ok": False,
                "status": "denied",
                "error": f"ACCESO DENEGADO: {redact_secrets(str(exc))}",
            },
            ensure_ascii=False,
        )

    try:
        clean_idea = validate_coding_goal(idea)
        resolved_repo = _resolve_default_repo_path(repo_path)
        if isinstance(tier, bool) or not isinstance(tier, int) or tier not in (1, 2, 3):
            raise ValueError(f"tier must be 1, 2, or 3 (got {tier!r})")
        _validate_bool_flag("force_full", force_full)
        _validate_bool_flag("enforce_mutation_gate", enforce_mutation_gate)
        _validate_bool_flag("enable_adversarial_judge", enable_adversarial_judge)
        _validate_bool_flag("strict_static_judge", strict_static_judge)
    except (ValueError, SecurityViolationError) as exc:
        return json.dumps(
            {
                "ok": False,
                "status": "rejected",
                "error": redact_secrets(str(exc)),
            },
            ensure_ascii=False,
        )

    from coding_harness.asdd.pipeline import ASDDPipeline

    pipeline = ASDDPipeline(repo_path=resolved_repo)
    run = await pipeline.run(
        idea=clean_idea,
        tier=tier,
        force_full=force_full,
        enforce_mutation_gate=enforce_mutation_gate,
        enable_adversarial_judge=enable_adversarial_judge,
        strict_static_judge=strict_static_judge,
    )

    return json.dumps(
        {
            "ok": run.status == "COMPLETED",
            "run_id": run.run_id,
            "status": run.status,
            "tier": run.tier,
            "delivery_branch": run.delivery_branch,
            "head_sha": run.head_sha,
            "last_committed_slice": run.last_committed_slice,
            "error_message": run.error_message,
        },
        ensure_ascii=False,
    )


__all__ = [
    "_parse_backend",
    "_resolve_default_repo_path",
    "build_harness_task",
    "format_job_status_dict",
    "format_run_result_dict",
    "get_shared_coding_worker",
    "set_shared_coding_worker",
    "tool_abort_coding_job",
    "tool_get_coding_job_status",
    "tool_run_coding_harness",
    "tool_start_coding_job",
    "tool_start_idea_pipeline",
    "validate_base_ref",
    "validate_coding_goal",
    "validate_model_override",
]
