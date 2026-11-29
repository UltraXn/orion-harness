"""High-level coding harness runner (worktree + verification + auto-commit) and background worker."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from .backends import create_backend
from .backends.native import NativeCodingBackend  # noqa: F401 - ensures NATIVE registration
from .contracts import (
    BackendKind,
    CodingBackend,
    EventCallback,
    EventKind,
    HarnessEvent,
    HarnessRunResult,
    HarnessTask,
    JobStatus,
)
from .safety import redact_secrets, require_level_zero
from .store import CodingJobStore
from .verifier import verify_worktree
from .worktree_ops import (
    WorktreeSession,
    cleanup_worktree,
    commit_changes,
    create_worktree,
    get_changed_files,
    get_diff,
)

logger = logging.getLogger("orionXn.coding_harness.loop")

NotifyCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]

_TERMINAL_STATUS_VALUES: frozenset[str] = frozenset(
    {
        JobStatus.COMPLETED.value,
        JobStatus.FAILED.value,
        JobStatus.ABORTED.value,
        JobStatus.DOOM_LOOP.value,
    }
)

_EPHEMERAL_CACHE_PARTS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)


def _is_ephemeral_cache_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if any(part in _EPHEMERAL_CACHE_PARTS for part in parts):
        return True
    return rel_path.endswith((".pyc", ".pyo"))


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


class CodingHarnessRunner:
    """Orchestrates worktree isolation, backend execution, post-run verification, and gated commits."""

    def __init__(
        self,
        inference_client: Any | None = None,
        backend_overrides: Mapping[BackendKind, CodingBackend] | None = None,
        approval_gate: Callable[[str, str, str], Awaitable[bool]] | None = None,
    ) -> None:
        self.inference_client = inference_client
        self._backend_overrides: dict[BackendKind, CodingBackend] = {}
        self.approval_gate = approval_gate
        if backend_overrides:
            for key, backend in backend_overrides.items():
                resolved_key = key if isinstance(key, BackendKind) else BackendKind(key)
                self._backend_overrides[resolved_key] = backend

    def _resolve_backend(self, kind: BackendKind) -> CodingBackend:
        if kind in self._backend_overrides:
            return self._backend_overrides[kind]
        if kind == BackendKind.NATIVE and self.inference_client is not None:
            return create_backend(kind, inference_client=self.inference_client)
        return create_backend(kind)

    async def run(
        self,
        task: HarnessTask,
        *,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
        approval_gate: Callable[[str, str, str], Awaitable[bool]] | None = None,
    ) -> HarnessRunResult:
        """Execute a coding task end-to-end with fail-closed verification and commit gates."""
        require_level_zero(task.permission_level)
        loop = asyncio.get_running_loop()
        started_at = loop.time()

        backend = self._resolve_backend(task.config.backend)
        available, reason = await backend.is_available()
        if not available:
            err = redact_secrets(f"Backend {task.config.backend.value!r} unavailable: {reason}")
            await _emit_event(on_event, HarnessEvent(kind=EventKind.ERROR, step=0, message=err))
            return HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=task.config.backend,
                error=err,
                events_count=1,
                duration_secs=max(0.0, loop.time() - started_at),
            )

        session: WorktreeSession | None = None
        if task.config.use_worktree:
            session = await create_worktree(task.repo_path, task.task_id, base_ref=task.base_ref)
            workdir = session.worktree_path
        else:
            workdir = await asyncio.to_thread(lambda: Path(task.repo_path).resolve())

        try:
            result = await backend.execute(task, workdir, on_event=on_event, cancel_event=cancel_event)

            has_git = await asyncio.to_thread(lambda: (workdir / ".git").exists())
            if has_git:
                raw_changed = await get_changed_files(workdir)
                changed_files = [p for p in raw_changed if not _is_ephemeral_cache_path(p)]
                diff_text, _ = await get_diff(workdir)
            else:
                changed_files = [p for p in result.changed_files if not _is_ephemeral_cache_path(p)]
                diff_text = result.diff

            # Post-run verification guarantee covers both native and external CLI backends.
            if task.config.run_verifier and result.status == JobStatus.COMPLETED and result.verification is None:
                report = await verify_worktree(
                    workdir,
                    changed_files,
                    task=task,
                    config=task.config,
                    diff_text=diff_text,
                    cancel_event=cancel_event,
                )
                result.events_count += 1
                try:
                    import telemetry as _telemetry_mod

                    with _telemetry_mod.span(
                        "tool",
                        "coding_verifier",
                        caller="coding_harness",
                        task_id=task.task_id,
                        passed=report.passed,
                        judgment_day=report.judgment_day_verdict,
                        checks_count=len(report.checks),
                    ) as v_span:
                        if not report.passed:
                            v_span.fail(
                                Exception(f"Verifier failed: {report.error_signature}"),
                                "error",
                            )
                except Exception as exc:
                    logger.debug("Failed to record verifier telemetry span: %s", exc)

                await _emit_event(
                    on_event,
                    HarnessEvent(
                        kind=EventKind.VERIFY_RESULT,
                        step=result.iterations_used,
                        message=(
                            f"Post-run verification {'passed' if report.passed else 'failed'} "
                            f"(jd={report.judgment_day_verdict})"
                        ),
                        payload={
                            "passed": report.passed,
                            "error_signature": report.error_signature,
                            "judgment_day_verdict": report.judgment_day_verdict,
                            "checks": [
                                {"name": chk.name, "passed": chk.passed, "summary": chk.summary}
                                for chk in report.checks
                            ],
                        },
                    ),
                )
                result.verification = report
                if not report.passed:
                    failed_checks = ", ".join(chk.name for chk in report.checks if not chk.passed) or "verification"
                    err = redact_secrets(f"Post-run verification failed: {failed_checks}")
                    result.status = JobStatus.FAILED
                    result.error = err
                    result.events_count += 1
                    await _emit_event(
                        on_event, HarnessEvent(kind=EventKind.ERROR, step=result.iterations_used, message=err)
                    )

            verifier_ok = (not task.config.run_verifier) or (
                result.verification is not None and result.verification.passed
            )
            if task.config.auto_commit and result.status == JobStatus.COMPLETED and changed_files and verifier_ok:
                goal_summary = " ".join(task.goal.splitlines()).strip()[:72] or "coding task"
                effective_gate = approval_gate if approval_gate is not None else self.approval_gate
                commit_approved = True
                if effective_gate is not None:
                    try:
                        commit_approved = await effective_gate(task.task_id, "git_auto_commit", goal_summary)
                    except Exception as gate_exc:
                        logger.warning("Approval gate error on %s: %s", task.task_id, gate_exc)
                        commit_approved = False

                if not commit_approved:
                    result.events_count += 1
                    await _emit_event(
                        on_event,
                        HarnessEvent(
                            kind=EventKind.CHECKPOINT,
                            step=result.iterations_used,
                            message="Commit skipped: human approval denied or expired",
                            payload={"action_type": "git_auto_commit", "approved": False},
                        ),
                    )
                else:
                    commit_res = await commit_changes(
                        workdir,
                        changed_files,
                        f"feat(orion-harness): {goal_summary}",
                    )
                    if commit_res.get("ok"):
                        result.commit_sha = str(commit_res["commit_sha"])
                    else:
                        err = redact_secrets(f"Auto-commit failed: {commit_res.get('error', 'unknown error')}")
                        result.status = JobStatus.FAILED
                        result.error = err
                        result.events_count += 1
                        await _emit_event(
                            on_event, HarnessEvent(kind=EventKind.ERROR, step=result.iterations_used, message=err)
                        )

            result.branch_name = session.branch_name if session is not None else result.branch_name
            result.worktree_path = str(workdir)
            result.diff = diff_text
            result.changed_files = changed_files
            result.duration_secs = max(0.0, loop.time() - started_at)
            return result
        except BaseException:
            await self._safe_cleanup(session)
            raise

    @staticmethod
    async def _safe_cleanup(session: WorktreeSession | None) -> None:
        """Helper ensuring worktree cleanup on unhandled runner failures."""
        if session is not None:
            with contextlib.suppress(Exception):
                await cleanup_worktree(session, delete_branch=True)


_MAX_CACHED_RESULTS = 100


class CodingHarnessWorker:
    """Async background job manager backed by SQLite WAL persistence and CodingHarnessRunner."""

    def __init__(
        self,
        store: CodingJobStore | None = None,
        runner: CodingHarnessRunner | None = None,
        notify_fn: NotifyCallback | None = None,
        *,
        concurrency_limit: int = 1,
        approval_gate: Callable[[str, str, str], Awaitable[bool]] | None = None,
    ) -> None:
        self.store = store or CodingJobStore()
        self.approval_gate = approval_gate
        self.runner = runner or CodingHarnessRunner(approval_gate=approval_gate)
        if runner is not None and approval_gate is not None and getattr(runner, "approval_gate", None) is None:
            self.runner.approval_gate = approval_gate
        self.notify_fn = notify_fn
        self._concurrency_semaphore = asyncio.Semaphore(max(1, concurrency_limit))
        self._active_tasks: dict[str, asyncio.Task[HarnessRunResult]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._results: dict[str, HarnessRunResult] = {}
        self._abort_requested: set[str] = set()

    def _store_result(self, job_id: str, result: HarnessRunResult) -> None:
        self._results.pop(job_id, None)
        self._results[job_id] = result
        while len(self._results) > _MAX_CACHED_RESULTS:
            oldest_key = next(iter(self._results))
            self._results.pop(oldest_key, None)

    async def initialize(self, *, mark_interrupted: bool = False) -> None:
        """Initialize the backing SQLite WAL job store."""
        await self.store.initialize()
        if mark_interrupted:
            await self.store.mark_interrupted_jobs_failed()

    async def _notify(self, event_name: str, payload: dict[str, Any]) -> None:
        if self.notify_fn is None:
            return
        safe_payload = _redact_nested(payload)
        try:
            maybe_awaitable = self.notify_fn(event_name, safe_payload if isinstance(safe_payload, dict) else {})
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception as exc:
            logger.debug("Worker notify_fn failed on %s: %s", event_name, exc)

    async def start_job(self, task: HarnessTask) -> str:
        """Validate permissions, persist QUEUED state, spawn background task, and return `job_id`."""
        require_level_zero(task.permission_level)
        existing_task = self._active_tasks.get(task.task_id)
        if existing_task is not None and not existing_task.done():
            raise ValueError(f"Coding job {task.task_id!r} is already active")

        await self.store.create_job(task)
        cancel_event = asyncio.Event()
        self._cancel_events[task.task_id] = cancel_event
        bg_task: asyncio.Task[HarnessRunResult] = asyncio.create_task(
            self.run_job(task),
            name=f"coding_harness_{task.task_id}",
        )
        self._active_tasks[task.task_id] = bg_task
        await self._notify(
            "job_queued",
            {"job_id": task.task_id, "goal": task.goal, "backend": task.config.backend.value},
        )
        return task.task_id

    async def run_job(self, task: HarnessTask) -> HarnessRunResult:
        """Execute a coding job while streaming checkpoints and updating SQLite status."""
        require_level_zero(task.permission_level)
        existing_row = await self.store.get_job(task.task_id)
        if existing_row is None:
            await self.store.create_job(task)

        cancel_event = self._cancel_events.setdefault(task.task_id, asyncio.Event())

        async def _on_event(event: HarnessEvent) -> None:
            try:
                await self.store.append_checkpoint(task.task_id, event)
            except Exception as exc:
                logger.warning("Failed to persist checkpoint for job %s: %s", task.task_id, exc)
            if event.kind in (EventKind.VERIFY_RESULT, EventKind.ERROR, EventKind.DONE):
                await self._notify(
                    f"event_{event.kind.value}",
                    {
                        "job_id": task.task_id,
                        "step": event.step,
                        "message": event.message,
                        "payload": event.payload,
                    },
                )

        try:
            if task.task_id in self._abort_requested or cancel_event.is_set():
                self._abort_requested.add(task.task_id)
                cancel_event.set()
                await self.store.update_job(task.task_id, status=JobStatus.ABORTED, error="Aborted before start")
                aborted_result = HarnessRunResult(
                    task_id=task.task_id,
                    status=JobStatus.ABORTED,
                    backend=task.config.backend,
                    error="Aborted before start",
                )
                self._store_result(task.task_id, aborted_result)
                await self._notify(
                    "job_finished",
                    {
                        "job_id": task.task_id,
                        "status": JobStatus.ABORTED.value,
                        "error": aborted_result.error,
                    },
                )
                return aborted_result

            await self.store.update_job(task.task_id, status=JobStatus.RUNNING)
            await self._notify("job_running", {"job_id": task.task_id, "backend": task.config.backend.value})

            telemetry_mod: Any = None
            try:
                import telemetry as _tel

                telemetry_mod = _tel
            except Exception:
                telemetry_mod = None

            span_cm = (
                telemetry_mod.span(
                    "tool",
                    "coding_harness",
                    caller="coding_harness",
                    job_id=task.task_id,
                    backend=task.config.backend.value,
                    goal=task.goal[:120],
                )
                if telemetry_mod is not None
                else contextlib.nullcontext()
            )

            with span_cm as active_span:
                async with self._concurrency_semaphore:
                    result = await self.runner.run(task, on_event=_on_event, cancel_event=cancel_event)
                if active_span is not None and hasattr(active_span, "attrs"):
                    active_span.attrs["status"] = result.status.value
                    active_span.attrs["iterations"] = result.iterations_used
                    if result.commit_sha:
                        active_span.attrs["commit_sha"] = result.commit_sha[:8]
                    if result.changed_files:
                        active_span.attrs["files_changed"] = len(result.changed_files)
                if result.status == JobStatus.FAILED and active_span is not None and hasattr(active_span, "fail"):
                    active_span.fail(Exception(result.error or "Coding harness job failed"), "error")
            if task.task_id in self._abort_requested and result.status not in (
                JobStatus.COMPLETED,
                JobStatus.DOOM_LOOP,
            ):
                result.status = JobStatus.ABORTED

            await self.store.update_job(
                task.task_id,
                status=result.status,
                branch_name=result.branch_name,
                worktree_path=result.worktree_path,
                summary=result.summary,
                error=result.error,
                commit_sha=result.commit_sha,
                iterations_used=result.iterations_used,
            )
            self._store_result(task.task_id, result)
            await self._notify(
                "job_finished",
                {
                    "job_id": task.task_id,
                    "status": result.status.value,
                    "summary": result.summary,
                    "error": result.error,
                    "commit_sha": result.commit_sha,
                    "iterations_used": result.iterations_used,
                },
            )
            return result
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await asyncio.shield(
                    self.store.update_job(
                        task.task_id,
                        status=JobStatus.ABORTED,
                        error="Job cancelled",
                    )
                )
            raise
        except Exception as exc:
            err = redact_secrets(f"{type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                await self.store.append_checkpoint(
                    task.task_id,
                    HarnessEvent(kind=EventKind.ERROR, step=0, message=err),
                )
            with contextlib.suppress(Exception):
                await self.store.update_job(task.task_id, status=JobStatus.FAILED, error=err)
            failed_result = HarnessRunResult(
                task_id=task.task_id,
                status=JobStatus.FAILED,
                backend=task.config.backend,
                error=err,
            )
            self._store_result(task.task_id, failed_result)
            await self._notify(
                "job_finished",
                {"job_id": task.task_id, "status": JobStatus.FAILED.value, "error": err},
            )
            return failed_result
        finally:
            self._active_tasks.pop(task.task_id, None)
            self._cancel_events.pop(task.task_id, None)
            self._abort_requested.discard(task.task_id)

    async def get_status(self, job_id: str) -> dict[str, Any] | None:
        """Return persisted job metadata, recent checkpoints, and active execution state."""
        job = await self.store.get_job(job_id)
        if job is None:
            return None
        checkpoints = await self.store.get_checkpoints(job_id, limit=50)
        active = self._active_tasks.get(job_id)
        is_active = active is not None and not active.done()
        return {
            **job,
            "checkpoints": checkpoints,
            "is_active": is_active,
        }

    async def list_jobs(self, status: JobStatus | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """List recent coding jobs from the SQLite WAL store."""
        return await self.store.list_jobs(status=status, limit=limit)

    async def request_abort(self, job_id: str) -> bool:
        """Signal an active job's `cancel_event` and mark its persisted status as ABORTED."""
        cancel_event = self._cancel_events.get(job_id)
        active = self._active_tasks.get(job_id)
        job = await self.store.get_job(job_id)

        if job is None and cancel_event is None:
            return False
        if job is not None and job.get("status") in _TERMINAL_STATUS_VALUES and (active is None or active.done()):
            return False

        self._abort_requested.add(job_id)
        if cancel_event is not None:
            cancel_event.set()
        if job is not None:
            await self.store.update_job(job_id, status=JobStatus.ABORTED, error="Abort requested")
        await self._notify("job_abort_requested", {"job_id": job_id})
        return True

    async def wait_job(self, job_id: str, timeout: float | None = None) -> HarnessRunResult | None:
        """Await an active background job or return its completed/persisted result."""
        active = self._active_tasks.get(job_id)
        if active is not None:
            if timeout is not None:
                return await asyncio.wait_for(asyncio.shield(active), timeout=timeout)
            return await active
        if job_id in self._results:
            return self._results[job_id]
        job = await self.store.get_job(job_id)
        if job is None:
            return None
        return HarnessRunResult(
            task_id=job["job_id"],
            status=JobStatus(job["status"]),
            backend=BackendKind(job["backend"]),
            branch_name=job.get("branch_name"),
            worktree_path=job.get("worktree_path"),
            summary=job.get("summary") or "",
            iterations_used=int(job.get("iterations_used") or 0),
            commit_sha=job.get("commit_sha"),
            error=job.get("error"),
        )

    async def close(self) -> None:
        """Gracefully abort active jobs, await cleanup, and checkpoint/close the SQLite WAL store."""
        for job_id, cancel_event in list(self._cancel_events.items()):
            self._abort_requested.add(job_id)
            cancel_event.set()

        pending = [task for task in self._active_tasks.values() if not task.done()]
        if pending:
            _done, still_pending = await asyncio.wait(pending, timeout=2.0)
            if still_pending:
                for task in still_pending:
                    task.cancel()
                await asyncio.gather(*still_pending, return_exceptions=True)

        await self.store.close()


__all__ = [
    "CodingHarnessRunner",
    "CodingHarnessWorker",
    "NotifyCallback",
]
