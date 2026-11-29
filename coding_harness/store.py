"""SQLite WAL persistence store for coding harness jobs and event checkpoints."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .asdd.models import Decision, PipelineRun
from .contracts import EventKind, HarnessEvent, HarnessTask, JobStatus
from .safety import redact_secrets

_UNSET = object()

_UPDATABLE_JOB_COLUMNS: frozenset[str] = frozenset(
    {
        "status",
        "branch_name",
        "worktree_path",
        "summary",
        "error",
        "commit_sha",
        "iterations_used",
    }
)

_JOB_COLUMN_UPDATE_SQL: dict[str, str] = {
    "status": "UPDATE coding_jobs SET status = ?, updated_at = ? WHERE job_id = ?",
    "branch_name": "UPDATE coding_jobs SET branch_name = ?, updated_at = ? WHERE job_id = ?",
    "worktree_path": "UPDATE coding_jobs SET worktree_path = ?, updated_at = ? WHERE job_id = ?",
    "summary": "UPDATE coding_jobs SET summary = ?, updated_at = ? WHERE job_id = ?",
    "error": "UPDATE coding_jobs SET error = ?, updated_at = ? WHERE job_id = ?",
    "commit_sha": "UPDATE coding_jobs SET commit_sha = ?, updated_at = ? WHERE job_id = ?",
    "iterations_used": "UPDATE coding_jobs SET iterations_used = ?, updated_at = ? WHERE job_id = ?",
}

_CREATE_JOBS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS coding_jobs (
    job_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    repo_path TEXT NOT NULL,
    backend TEXT NOT NULL,
    status TEXT NOT NULL,
    branch_name TEXT,
    worktree_path TEXT,
    summary TEXT,
    error TEXT,
    commit_sha TEXT,
    iterations_used INTEGER NOT NULL DEFAULT 0,
    permission_level INTEGER NOT NULL DEFAULT 0,
    requester_id INTEGER NOT NULL DEFAULT 0,
    config_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

_CREATE_CHECKPOINTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS coding_checkpoints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    event_kind TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES coding_jobs(job_id) ON DELETE CASCADE
)
"""

_CREATE_JOBS_STATUS_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_coding_jobs_status_updated ON coding_jobs(status, updated_at DESC)"
)
_CREATE_CHECKPOINTS_JOB_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_coding_checkpoints_job_id ON coding_checkpoints(job_id, id)"
)

_INSERT_JOB_SQL = """
INSERT INTO coding_jobs (
    job_id, goal, repo_path, backend, status,
    branch_name, worktree_path, summary, error, commit_sha,
    iterations_used, permission_level, requester_id, config_json,
    created_at, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_SELECT_JOB_BY_ID_SQL = """
SELECT
    job_id, goal, repo_path, backend, status,
    branch_name, worktree_path, summary, error, commit_sha,
    iterations_used, permission_level, requester_id, config_json,
    created_at, updated_at
FROM coding_jobs
WHERE job_id = ?
"""

_SELECT_JOBS_ALL_SQL = """
SELECT
    job_id, goal, repo_path, backend, status,
    branch_name, worktree_path, summary, error, commit_sha,
    iterations_used, permission_level, requester_id, config_json,
    created_at, updated_at
FROM coding_jobs
ORDER BY updated_at DESC, created_at DESC
LIMIT ?
"""

_SELECT_JOBS_BY_STATUS_SQL = """
SELECT
    job_id, goal, repo_path, backend, status,
    branch_name, worktree_path, summary, error, commit_sha,
    iterations_used, permission_level, requester_id, config_json,
    created_at, updated_at
FROM coding_jobs
WHERE status = ?
ORDER BY updated_at DESC, created_at DESC
LIMIT ?
"""

_INSERT_CHECKPOINT_SQL = """
INSERT INTO coding_checkpoints (
    job_id, step, event_kind, message, payload_json, created_at
) VALUES (?, ?, ?, ?, ?, ?)
"""

_SELECT_CHECKPOINTS_SQL = """
SELECT id, job_id, step, event_kind, message, payload_json, created_at
FROM (
    SELECT id, job_id, step, event_kind, message, payload_json, created_at
    FROM coding_checkpoints
    WHERE job_id = ?
    ORDER BY id DESC
    LIMIT ?
)
ORDER BY id ASC
"""

_MARK_INTERRUPTED_SQL = """
UPDATE coding_jobs
SET
    status = ?,
    error = COALESCE(error, ?),
    updated_at = ?
WHERE status IN (?, ?, ?)
"""

_CREATE_PIPELINE_RUNS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    idea TEXT NOT NULL,
    tier TEXT NOT NULL,
    current_stage TEXT NOT NULL,
    last_committed_slice INTEGER DEFAULT 0,
    worktree_path TEXT NOT NULL,
    delivery_branch TEXT NOT NULL,
    head_sha TEXT NOT NULL,
    locked_test_hashes_json TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_CREATE_PIPELINE_DECISIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    question TEXT NOT NULL,
    options_json TEXT NOT NULL,
    selected_option TEXT NOT NULL,
    rationale TEXT NOT NULL,
    arbiter_status TEXT NOT NULL,
    needs_review INTEGER NOT NULL,
    adr_path TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES pipeline_runs (run_id)
);
"""

_UPSERT_PIPELINE_RUN_SQL = """
INSERT INTO pipeline_runs (
    run_id, idea, tier, current_stage, last_committed_slice,
    worktree_path, delivery_branch, head_sha, locked_test_hashes_json,
    status, error_message, created_at, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(run_id) DO UPDATE SET
    idea = excluded.idea,
    tier = excluded.tier,
    current_stage = excluded.current_stage,
    last_committed_slice = excluded.last_committed_slice,
    worktree_path = excluded.worktree_path,
    delivery_branch = excluded.delivery_branch,
    head_sha = excluded.head_sha,
    locked_test_hashes_json = excluded.locked_test_hashes_json,
    status = excluded.status,
    error_message = excluded.error_message,
    updated_at = excluded.updated_at;
"""

_SELECT_PIPELINE_RUN_SQL = """
SELECT run_id, idea, tier, current_stage, last_committed_slice,
       worktree_path, delivery_branch, head_sha, locked_test_hashes_json,
       status, error_message, created_at, updated_at
FROM pipeline_runs
WHERE run_id = ?;
"""

_UPSERT_PIPELINE_DECISION_SQL = """
INSERT INTO pipeline_decisions (
    decision_id, run_id, question, options_json, selected_option,
    rationale, arbiter_status, needs_review, adr_path, created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(decision_id) DO UPDATE SET
    run_id = excluded.run_id,
    question = excluded.question,
    options_json = excluded.options_json,
    selected_option = excluded.selected_option,
    rationale = excluded.rationale,
    arbiter_status = excluded.arbiter_status,
    needs_review = excluded.needs_review,
    adr_path = excluded.adr_path;
"""

_SELECT_DECISIONS_BY_RUN_SQL = """
SELECT decision_id, run_id, question, options_json, selected_option,
       rationale, arbiter_status, needs_review, adr_path, created_at
FROM pipeline_decisions
WHERE run_id = ?
ORDER BY created_at ASC;
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact_nested(value: Any, *, _depth: int = 0) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if _depth >= 8:
        if isinstance(value, dict | list | tuple):
            return redact_secrets(str(value))
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else str(k)): _redact_nested(v, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_nested(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return [_redact_nested(item, _depth=_depth + 1) for item in value]
    return value


def _serialize_config(task: HarnessTask) -> str:
    raw = dataclasses.asdict(task.config)
    redacted = _redact_nested(raw)
    return redact_secrets(json.dumps(redacted, ensure_ascii=False, sort_keys=True, default=str))


def _row_to_job_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    cfg_raw = data.get("config_json")
    if isinstance(cfg_raw, str) and cfg_raw:
        try:
            data["config"] = json.loads(cfg_raw)
        except json.JSONDecodeError:
            data["config"] = None
    else:
        data["config"] = None
    return data


def _row_to_checkpoint_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    payload_raw = data.get("payload_json")
    if isinstance(payload_raw, str) and payload_raw:
        try:
            data["payload"] = json.loads(payload_raw)
        except json.JSONDecodeError:
            data["payload"] = None
    else:
        data["payload"] = None
    return data


class CodingJobStore:
    """Async-safe SQLite WAL persistence layer for coding harness jobs and checkpoints."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path: Path = Path("data/coding_harness.db") if db_path is None else Path(db_path)
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_schema_on_conn(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(_CREATE_JOBS_TABLE_SQL)
        conn.execute(_CREATE_CHECKPOINTS_TABLE_SQL)
        conn.execute(_CREATE_JOBS_STATUS_INDEX_SQL)
        conn.execute(_CREATE_CHECKPOINTS_JOB_INDEX_SQL)
        conn.execute(_CREATE_PIPELINE_RUNS_TABLE_SQL)
        conn.execute(_CREATE_PIPELINE_DECISIONS_TABLE_SQL)
        conn.commit()
        self._initialized = True

    def _sync_initialize(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_schema_on_conn(conn)
            finally:
                conn.close()

    async def initialize(self) -> None:
        """Create database directories, enable SQLite WAL mode, and ensure tables exist."""
        await asyncio.to_thread(self._sync_initialize)

    def _sync_create_job(self, task: HarnessTask) -> dict[str, Any]:
        now = _now_iso()
        goal_clean = redact_secrets(task.goal)
        backend_val = task.config.backend.value if isinstance(task.config.backend, Enum) else str(task.config.backend)
        cfg_json = _serialize_config(task)

        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                with conn:
                    conn.execute(
                        _INSERT_JOB_SQL,
                        (
                            task.task_id,
                            goal_clean,
                            str(task.repo_path),
                            backend_val,
                            JobStatus.QUEUED.value,
                            None,
                            None,
                            None,
                            None,
                            None,
                            0,
                            int(task.permission_level),
                            int(task.requester_id),
                            cfg_json,
                            now,
                            now,
                        ),
                    )
                cur = conn.execute(_SELECT_JOB_BY_ID_SQL, (task.task_id,))
                row = cur.fetchone()
                assert row is not None
                return _row_to_job_dict(row)
            finally:
                conn.close()

    async def create_job(self, task: HarnessTask) -> dict[str, Any]:
        """Insert a new job record in QUEUED status and return its persisted dict."""
        return await asyncio.to_thread(self._sync_create_job, task)

    def _sync_update_job(self, job_id: str, fields: dict[str, Any]) -> None:
        for col in fields:
            if col not in _UPDATABLE_JOB_COLUMNS:
                raise ValueError(f"Column {col!r} is not in updatable job columns whitelist")

        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                with conn:
                    for col, value in fields.items():
                        sql = _JOB_COLUMN_UPDATE_SQL[col]
                        conn.execute(sql, (value, now, job_id))
            finally:
                conn.close()

    async def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus | str | Any = _UNSET,
        branch_name: str | Any | None = _UNSET,
        worktree_path: str | Any | None = _UNSET,
        summary: str | Any | None = _UNSET,
        error: str | Any | None = _UNSET,
        commit_sha: str | Any | None = _UNSET,
        iterations_used: int | Any = _UNSET,
    ) -> None:
        """Update selected allowlisted columns on an existing coding job atomically."""
        fields: dict[str, Any] = {}
        if status is not _UNSET:
            fields["status"] = status.value if isinstance(status, JobStatus) else JobStatus(status).value
        if branch_name is not _UNSET:
            fields["branch_name"] = str(branch_name) if branch_name is not None else None
        if worktree_path is not _UNSET:
            fields["worktree_path"] = str(worktree_path) if worktree_path is not None else None
        if summary is not _UNSET:
            fields["summary"] = redact_secrets(str(summary)) if summary is not None else None
        if error is not _UNSET:
            fields["error"] = redact_secrets(str(error)) if error is not None else None
        if commit_sha is not _UNSET:
            fields["commit_sha"] = str(commit_sha) if commit_sha is not None else None
        if iterations_used is not _UNSET:
            if isinstance(iterations_used, bool) or not isinstance(iterations_used, int) or iterations_used < 0:
                raise ValueError(f"iterations_used must be a non-negative int (got {iterations_used!r})")
            fields["iterations_used"] = iterations_used

        if not fields:
            return

        await asyncio.to_thread(self._sync_update_job, job_id, fields)

    def _sync_append_checkpoint(self, job_id: str, event: HarnessEvent) -> None:
        event_kind = event.kind.value if isinstance(event.kind, EventKind) else str(event.kind)
        message_clean = redact_secrets(event.message)
        payload_clean = _redact_nested(event.payload) if event.payload else {}
        payload_json = redact_secrets(json.dumps(payload_clean, ensure_ascii=False, sort_keys=True, default=str))
        created_at = event.timestamp or _now_iso()

        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                with conn:
                    conn.execute(
                        _INSERT_CHECKPOINT_SQL,
                        (job_id, int(event.step), event_kind, message_clean, payload_json, created_at),
                    )
            finally:
                conn.close()

    async def append_checkpoint(self, job_id: str, event: HarnessEvent) -> None:
        """Persist a secret-redacted HarnessEvent checkpoint for the given job."""
        await asyncio.to_thread(self._sync_append_checkpoint, job_id, event)

    def _sync_get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                cur = conn.execute(_SELECT_JOB_BY_ID_SQL, (job_id,))
                row = cur.fetchone()
                return _row_to_job_dict(row) if row is not None else None
            finally:
                conn.close()

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a persisted coding job dict by `job_id`, or `None` if not found."""
        return await asyncio.to_thread(self._sync_get_job, job_id)

    def _sync_list_jobs(self, status_val: str | None, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                if status_val is None:
                    cur = conn.execute(_SELECT_JOBS_ALL_SQL, (limit,))
                else:
                    cur = conn.execute(_SELECT_JOBS_BY_STATUS_SQL, (status_val, limit))
                return [_row_to_job_dict(row) for row in cur.fetchall()]
            finally:
                conn.close()

    async def list_jobs(self, status: JobStatus | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """List recent coding jobs ordered by `updated_at DESC`, optionally filtered by status."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an int >= 1 (got {limit!r})")
        status_val = (
            status.value if isinstance(status, JobStatus) else (JobStatus(status).value if status is not None else None)
        )
        return await asyncio.to_thread(self._sync_list_jobs, status_val, limit)

    def _sync_get_checkpoints(self, job_id: str, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                cur = conn.execute(_SELECT_CHECKPOINTS_SQL, (job_id, limit))
                return [_row_to_checkpoint_dict(row) for row in cur.fetchall()]
            finally:
                conn.close()

    async def get_checkpoints(self, job_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to the most recent `limit` checkpoints for `job_id` in chronological order."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an int >= 1 (got {limit!r})")
        return await asyncio.to_thread(self._sync_get_checkpoints, job_id, limit)

    def _sync_mark_interrupted_jobs_failed(self) -> int:
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                with conn:
                    cur = conn.execute(
                        _MARK_INTERRUPTED_SQL,
                        (
                            JobStatus.FAILED.value,
                            "Interrupted before completion (process restart)",
                            now,
                            JobStatus.QUEUED.value,
                            JobStatus.RUNNING.value,
                            JobStatus.PAUSED.value,
                        ),
                    )
                    return int(cur.rowcount or 0)
            finally:
                conn.close()

    async def mark_interrupted_jobs_failed(self) -> int:
        """Mark any QUEUED, RUNNING, or PAUSED jobs as FAILED after a process restart."""
        return await asyncio.to_thread(self._sync_mark_interrupted_jobs_failed)

    def _sync_checkpoint_wal(self) -> None:
        with self._lock:
            if not self.db_path.exists():
                return
            conn = self._connect()
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                conn.commit()
            finally:
                conn.close()

    async def checkpoint_wal(self) -> None:
        """Flush and truncate the SQLite WAL file cleanly."""
        await asyncio.to_thread(self._sync_checkpoint_wal)

    async def close(self) -> None:
        """Checkpoint and truncate the WAL journal before releasing store resources."""
        await self.checkpoint_wal()

    def save_pipeline_run(self, run: PipelineRun) -> None:
        now = _now_iso()
        created_at = run.created_at or now
        updated_at = now
        hashes_json = json.dumps(run.locked_test_hashes, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                with conn:
                    conn.execute(
                        _UPSERT_PIPELINE_RUN_SQL,
                        (
                            run.run_id,
                            run.idea,
                            run.tier,
                            run.current_stage,
                            run.last_committed_slice,
                            run.worktree_path,
                            run.delivery_branch,
                            run.head_sha,
                            hashes_json,
                            run.status,
                            run.error_message,
                            created_at,
                            updated_at,
                        ),
                    )
            finally:
                conn.close()

    def get_pipeline_run(self, run_id: str) -> PipelineRun | None:
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                cur = conn.execute(_SELECT_PIPELINE_RUN_SQL, (run_id,))
                row = cur.fetchone()
                if row is None:
                    return None
                data = dict(row)
                locked_hashes = {}
                try:
                    locked_hashes = json.loads(data.get("locked_test_hashes_json") or "{}")
                except json.JSONDecodeError:
                    pass
                return PipelineRun(
                    run_id=data["run_id"],
                    idea=data["idea"],
                    tier=data["tier"],
                    current_stage=data["current_stage"],
                    last_committed_slice=int(data["last_committed_slice"]),
                    worktree_path=data["worktree_path"],
                    delivery_branch=data["delivery_branch"],
                    head_sha=data["head_sha"],
                    locked_test_hashes=locked_hashes,
                    status=data["status"],
                    error_message=data.get("error_message"),
                    created_at=data["created_at"],
                    updated_at=data["updated_at"],
                )
            finally:
                conn.close()

    def save_decision(self, decision: Decision) -> None:
        now = _now_iso()
        created_at = decision.created_at or now
        opts_json = json.dumps(decision.options, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                with conn:
                    conn.execute(
                        _UPSERT_PIPELINE_DECISION_SQL,
                        (
                            decision.decision_id,
                            decision.run_id,
                            decision.question,
                            opts_json,
                            decision.selected_option,
                            decision.rationale,
                            decision.arbiter_status,
                            1 if decision.needs_review else 0,
                            decision.adr_path,
                            created_at,
                        ),
                    )
            finally:
                conn.close()

    def get_decisions_for_run(self, run_id: str) -> list[Decision]:
        with self._lock:
            conn = self._connect()
            try:
                if not self._initialized:
                    self._ensure_schema_on_conn(conn)
                cur = conn.execute(_SELECT_DECISIONS_BY_RUN_SQL, (run_id,))
                rows = cur.fetchall()
                results = []
                for row in rows:
                    data = dict(row)
                    opts = []
                    try:
                        opts = json.loads(data.get("options_json") or "[]")
                    except json.JSONDecodeError:
                        pass
                    results.append(
                        Decision(
                            decision_id=data["decision_id"],
                            run_id=data["run_id"],
                            question=data["question"],
                            options=opts,
                            selected_option=data["selected_option"],
                            rationale=data["rationale"],
                            arbiter_status=data["arbiter_status"],
                            needs_review=bool(data["needs_review"]),
                            adr_path=data.get("adr_path"),
                            created_at=data["created_at"],
                        )
                    )
                return results
            finally:
                conn.close()

    def validate_resume_preconditions(
        self,
        run_id: str,
        repo_root: Path,
        current_head_sha: str | None = None,
    ) -> tuple[bool, str, PipelineRun | None]:
        run = self.get_pipeline_run(run_id)
        if run is None:
            return False, f"Pipeline run '{run_id}' not found", None

        wt = Path(run.worktree_path)
        if not wt.exists() or not wt.is_dir():
            return False, f"Worktree path does not exist or is not a directory: {wt}", run

        if current_head_sha is not None and run.head_sha != current_head_sha:
            return (
                False,
                f"Git HEAD mismatch: expected '{run.head_sha}', found '{current_head_sha}'",
                run,
            )

        for rel_path, expected_hash in run.locked_test_hashes.items():
            target_file = wt / rel_path
            if not target_file.exists():
                return False, f"Locked file mismatch: missing locked file '{rel_path}'", run
            actual_hash = hashlib.sha256(target_file.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                return (
                    False,
                    f"Locked file mismatch: hash changed for '{rel_path}' (expected {expected_hash[:8]}, got {actual_hash[:8]})",
                    run,
                )

        return True, "Preconditions verified", run


HarnessStore = CodingJobStore

__all__ = [
    "CodingJobStore",
    "HarnessStore",
]
