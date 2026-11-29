from __future__ import annotations

import asyncio
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

_EXTRA_ENV_SECRET_PATTERN = re.compile(
    r"""(?i)\b[A-Z0-9_]*(?:SECRET|KEY|TOKEN|PASSWORD|PASSWD|CREDENTIAL|DSN|DATABASE_URL)[A-Z0-9_]*\s*=\s*(?P<v>[^\s"'=\[\]]+)"""
)


def _sanitize_summary(text: str) -> str:
    from coding_harness.safety import redact_secrets

    cleaned = redact_secrets(text)

    def _repl(m: re.Match[str]) -> str:
        full = m.group(0)
        start_v, end_v = m.span("v")
        start_full = m.start(0)
        rel_start = start_v - start_full
        rel_end = end_v - start_full
        return f"{full[:rel_start]}[REDACTED:secret]{full[rel_end:]}"

    return _EXTRA_ENV_SECRET_PATTERN.sub(_repl, cleaned)


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


@dataclass
class RemoteApproval:
    token_id: str
    source: str
    action_type: str
    summary: str
    job_id: str | None
    created_at: float
    expires_at: float
    ttl_secs: float
    status: ApprovalStatus
    decided_by: str | None = None
    decided_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "source": self.source,
            "action_type": self.action_type,
            "summary": self.summary,
            "job_id": self.job_id,
            "created_at": float(self.created_at),
            "expires_at": float(self.expires_at),
            "ttl_secs": float(self.ttl_secs),
            "status": self.status.value,
            "decided_by": self.decided_by,
            "decided_at": float(self.decided_at) if self.decided_at is not None else None,
        }


class HudApprovalRegistry:
    """Fail-closed remote approval registry backed by SQLite WAL with TTL enforcement."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        default_ttl_secs: float = 60.0,
    ) -> None:
        if db_path is None:
            self.db_path = Path("data/hud_approvals.db")
        else:
            self.db_path = Path(db_path)

        self.default_ttl_secs = min(max(0.05, float(default_ttl_secs)), 60.0)
        self._lock = threading.RLock()
        self._waiters: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_db()

    def _init_db(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hud_approvals (
                token_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                action_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                job_id TEXT,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                ttl_secs REAL NOT NULL,
                status TEXT NOT NULL,
                decided_by TEXT,
                decided_at REAL
            );
            """
        )
        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_hud_approvals_pending
            ON hud_approvals(status, expires_at);
            """
        )
        self._conn.commit()

    @staticmethod
    def _row_to_approval(row: tuple[Any, ...]) -> RemoteApproval:
        (
            token_id,
            source,
            action_type,
            summary,
            job_id,
            created_at,
            expires_at,
            ttl_secs,
            status,
            decided_by,
            decided_at,
        ) = row
        return RemoteApproval(
            token_id=str(token_id),
            source=str(source),
            action_type=str(action_type),
            summary=str(summary),
            job_id=str(job_id) if job_id is not None else None,
            created_at=float(created_at),
            expires_at=float(expires_at),
            ttl_secs=float(ttl_secs),
            status=ApprovalStatus(str(status)),
            decided_by=str(decided_by) if decided_by is not None else None,
            decided_at=float(decided_at) if decided_at is not None else None,
        )

    def create(
        self,
        *,
        source: str,
        action_type: str,
        summary: str,
        job_id: str | None = None,
        ttl_secs: float | None = None,
        now: float | None = None,
    ) -> RemoteApproval:
        now_ts = float(now if now is not None else time.time())
        raw_ttl = float(ttl_secs if ttl_secs is not None else self.default_ttl_secs)
        clamped_ttl = min(max(0.05, raw_ttl), 60.0)
        expires_at = now_ts + clamped_ttl
        token_id = str(uuid.uuid4())
        sanitized_summary = _sanitize_summary(summary)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hud_approvals (
                    token_id, source, action_type, summary, job_id,
                    created_at, expires_at, ttl_secs, status, decided_by, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token_id,
                    source,
                    action_type,
                    sanitized_summary,
                    job_id,
                    now_ts,
                    expires_at,
                    clamped_ttl,
                    ApprovalStatus.PENDING.value,
                    None,
                    None,
                ),
            )
            self._conn.commit()

        return RemoteApproval(
            token_id=token_id,
            source=source,
            action_type=action_type,
            summary=sanitized_summary,
            job_id=job_id,
            created_at=now_ts,
            expires_at=expires_at,
            ttl_secs=clamped_ttl,
            status=ApprovalStatus.PENDING,
            decided_by=None,
            decided_at=None,
        )

    def list_pending(self, *, now: float | None = None, limit: int = 10) -> list[RemoteApproval]:
        now_ts = float(now if now is not None else time.time())
        with self._lock:
            # Mark overdue pending items as expired
            self._conn.execute(
                """
                UPDATE hud_approvals
                SET status = ?
                WHERE status = ? AND expires_at <= ?
                """,
                (ApprovalStatus.EXPIRED.value, ApprovalStatus.PENDING.value, now_ts),
            )
            self._conn.commit()

            cursor = self._conn.execute(
                """
                SELECT token_id, source, action_type, summary, job_id,
                       created_at, expires_at, ttl_secs, status, decided_by, decided_at
                FROM hud_approvals
                WHERE status = ? AND expires_at > ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (ApprovalStatus.PENDING.value, now_ts, int(limit)),
            )
            rows = cursor.fetchall()
            return [self._row_to_approval(row) for row in rows]

    def get(self, token_id: str, *, now: float | None = None) -> RemoteApproval | None:
        now_ts = float(now if now is not None else time.time())
        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT token_id, source, action_type, summary, job_id,
                       created_at, expires_at, ttl_secs, status, decided_by, decided_at
                FROM hud_approvals
                WHERE token_id = ?
                """,
                (token_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None

            approval = self._row_to_approval(row)
            if approval.status == ApprovalStatus.PENDING and now_ts >= approval.expires_at:
                self._conn.execute(
                    """
                    UPDATE hud_approvals
                    SET status = ?
                    WHERE token_id = ? AND status = ?
                    """,
                    (ApprovalStatus.EXPIRED.value, token_id, ApprovalStatus.PENDING.value),
                )
                self._conn.commit()
                approval.status = ApprovalStatus.EXPIRED
            return approval

    def resolve(
        self,
        token_id: str,
        *,
        approve: bool,
        decided_by: str,
        now: float | None = None,
    ) -> tuple[str, RemoteApproval | None]:
        now_ts = float(now if now is not None else time.time())
        waiter_to_notify: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None

        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT token_id, source, action_type, summary, job_id,
                       created_at, expires_at, ttl_secs, status, decided_by, decided_at
                FROM hud_approvals
                WHERE token_id = ?
                """,
                (token_id,),
            )
            row = cursor.fetchone()
            if not row:
                return ("not_found", None)

            current = self._row_to_approval(row)
            if current.status != ApprovalStatus.PENDING:
                return ("conflict", current)

            if now_ts >= current.expires_at:
                self._conn.execute(
                    """
                    UPDATE hud_approvals
                    SET status = ?
                    WHERE token_id = ? AND status = ?
                    """,
                    (ApprovalStatus.EXPIRED.value, token_id, ApprovalStatus.PENDING.value),
                )
                self._conn.commit()
                current.status = ApprovalStatus.EXPIRED
                return ("expired", current)

            new_status = ApprovalStatus.APPROVED if approve else ApprovalStatus.DENIED
            cur = self._conn.execute(
                """
                UPDATE hud_approvals
                SET status = ?, decided_by = ?, decided_at = ?
                WHERE token_id = ? AND status = ?
                """,
                (new_status.value, decided_by, now_ts, token_id, ApprovalStatus.PENDING.value),
            )
            if cur.rowcount == 0:
                self._conn.commit()
                cursor = self._conn.execute(
                    """
                    SELECT token_id, source, action_type, summary, job_id,
                           created_at, expires_at, ttl_secs, status, decided_by, decided_at
                    FROM hud_approvals
                    WHERE token_id = ?
                    """,
                    (token_id,),
                )
                updated_row = cursor.fetchone()
                return ("conflict", self._row_to_approval(updated_row) if updated_row else None)

            self._conn.commit()
            current.status = new_status
            current.decided_by = decided_by
            current.decided_at = now_ts

            waiter_to_notify = self._waiters.get(token_id)

        if waiter_to_notify is not None:
            loop, event = waiter_to_notify
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass

        return ("ok", current)

    async def wait_for_decision(
        self,
        token_id: str,
        *,
        poll_interval_secs: float = 0.05,
    ) -> ApprovalStatus:
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        with self._lock:
            self._waiters[token_id] = (loop, event)

        try:
            while True:
                rec = self.get(token_id)
                if rec is None:
                    return ApprovalStatus.EXPIRED
                if rec.status != ApprovalStatus.PENDING:
                    return rec.status

                remaining = rec.expires_at - time.time()
                if remaining <= 0:
                    self.get(token_id)
                    return ApprovalStatus.EXPIRED

                timeout = min(poll_interval_secs, remaining)
                try:
                    await asyncio.wait_for(event.wait(), timeout=max(0.001, timeout))
                except (asyncio.TimeoutError, TimeoutError):
                    pass

                if event.is_set():
                    rec = self.get(token_id)
                    if rec is not None and rec.status != ApprovalStatus.PENDING:
                        return rec.status
        finally:
            with self._lock:
                self._waiters.pop(token_id, None)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
