"""Telemetry bridge, approval gate, and Discord fallback for Coding Harness."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from coding_harness.approvals import ApprovalStatus, HudApprovalRegistry

from .contracts import EventKind, HarnessEvent, JobStatus
from .safety import redact_secrets

logger = logging.getLogger("orionXn.coding_harness.hud_bridge")

HUD_STALE_FALLBACK_SECS: float = 10.0

_TERMINAL_STATUS_STRINGS: frozenset[str] = frozenset(
    {
        JobStatus.COMPLETED.value,
        JobStatus.FAILED.value,
        JobStatus.ABORTED.value,
        JobStatus.DOOM_LOOP.value,
    }
)


def redact_nested(value: Any, *, _depth: int = 0) -> Any:
    """Recursively redacts sensitive strings across nested collections."""
    if isinstance(value, str):
        return redact_secrets(value)
    if _depth >= 8:
        if isinstance(value, dict | list | tuple):
            return redact_secrets(str(value))
        return value
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else k): redact_nested(v, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_nested(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_nested(item, _depth=_depth + 1) for item in value)
    return value


def _resolve_span_metadata(event: HarnessEvent) -> tuple[bool, str]:
    """Map HarnessEvent to (emit_span, status)."""
    payload = event.payload or {}
    if not isinstance(payload, dict):
        payload = {}

    if event.kind == EventKind.TOOL_RESULT:
        is_ok = bool(payload.get("ok", True))
        return True, "ok" if is_ok else "error"
    if event.kind == EventKind.VERIFY_RESULT:
        is_passed = bool(payload.get("passed", False))
        return True, "ok" if is_passed else "error"
    if event.kind == EventKind.ERROR:
        return True, "error"
    if event.kind == EventKind.DONE:
        return True, "ok"
    return False, "ok"


class HarnessHudBridge:
    """Bridges Coding Harness execution telemetry to HUD/Discord and gates dangerous actions."""

    def __init__(
        self,
        registry: HudApprovalRegistry,
        is_hud_online: Callable[[], bool],
        discord_notify: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
        telemetry_ingest: Callable[[list[dict[str, Any]]], int] | None = None,
    ) -> None:
        self.registry = registry
        self.is_hud_online = is_hud_online
        self.discord_notify = discord_notify
        if telemetry_ingest is not None:
            self._telemetry_ingest = telemetry_ingest
        else:
            try:
                import telemetry as _telemetry_mod

                self._telemetry_ingest = _telemetry_mod.ingest
            except Exception:
                self._telemetry_ingest = None

    def on_harness_event(self, job_id: str, event: HarnessEvent) -> None:
        """Process event, emit span if relevant, and apply secret redaction."""
        emit_span, span_status = _resolve_span_metadata(event)
        if not emit_span:
            return

        error_type = None if span_status == "ok" else "HarnessError"
        error_msg = None if span_status == "ok" else redact_secrets((event.message or "")[:256])
        raw_payload = event.payload if event.payload is not None else {}
        attrs = redact_nested(raw_payload)
        if not isinstance(attrs, dict):
            attrs = {"payload": attrs}

        span_dict: dict[str, Any] = {
            "span_id": uuid.uuid4().hex[:16],
            "trace_id": str(job_id)[:32],
            "parent_id": None,
            "node": "desktop",
            "caller": "coding_harness",
            "kind": "coding_harness",
            "name": f"{event.kind.value}:{event.step}",
            "status": span_status,
            "ts": time.time(),
            "duration_ms": 0.0,
            "error_type": error_type,
            "error_msg": error_msg,
            "attrs": attrs,
        }

        if self._telemetry_ingest is not None:
            try:
                self._telemetry_ingest([span_dict])
            except Exception as exc:
                logger.debug("Failed to ingest coding_harness telemetry span: %s", exc)

    async def on_job_notify(self, event_name: str, payload: dict[str, Any]) -> None:
        """Silence high-frequency non-terminal status changes and forward terminal notifications."""
        if self.discord_notify is None:
            return

        status_val = payload.get("status")
        status_str = status_val.value if hasattr(status_val, "value") else str(status_val or "")
        is_terminal = event_name == "job_finished" or status_str in _TERMINAL_STATUS_STRINGS
        if not is_terminal:
            return

        safe_payload = redact_nested(payload)
        out_payload = safe_payload if isinstance(safe_payload, dict) else {"data": safe_payload}

        try:
            res = self.discord_notify(event_name, out_payload)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning("Discord job notification failed on %s: %s", event_name, exc)

    async def request_approval(self, job_id: str, action_type: str, summary: str) -> bool:
        """Fail-closed approval gate. Emits approval token, falls back to Discord if offline."""
        try:
            approval = self.registry.create(
                source="coding_harness",
                action_type=action_type,
                summary=summary,
                job_id=job_id,
            )
        except Exception as exc:
            logger.warning("Failed to create approval token for job %s: %s", job_id, exc)
            return False

        hud_online = False
        try:
            hud_online = bool(self.is_hud_online())
        except Exception as exc:
            logger.debug("is_hud_online check failed: %s", exc)
            hud_online = False

        fallback_dispatched = False

        async def _dispatch_fallback() -> None:
            nonlocal fallback_dispatched
            if fallback_dispatched or self.discord_notify is None:
                return
            fallback_dispatched = True
            payload = {
                "token_id": approval.token_id,
                "job_id": job_id,
                "action_type": action_type,
                "summary": approval.summary,
                "expires_at": approval.expires_at,
                "ttl_secs": approval.ttl_secs,
            }
            try:
                res = self.discord_notify("approval_fallback", payload)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Discord approval fallback notify failed: %s", exc)

        if not hud_online:
            await _dispatch_fallback()

        watcher_task: asyncio.Task[None] | None = None
        if hud_online and self.discord_notify is not None:

            async def _watch_hud_stale() -> None:
                while not fallback_dispatched:
                    await asyncio.sleep(0.5)
                    rec = self.registry.get(approval.token_id)
                    if rec is None or rec.status != ApprovalStatus.PENDING:
                        break
                    try:
                        still_online = bool(self.is_hud_online())
                    except Exception:
                        still_online = False
                    if not still_online:
                        await _dispatch_fallback()
                        break

            watcher_task = asyncio.create_task(_watch_hud_stale())

        try:
            status = await self.registry.wait_for_decision(approval.token_id)
            return status == ApprovalStatus.APPROVED
        except Exception as exc:
            logger.warning("Error waiting for approval decision %s: %s", approval.token_id, exc)
            return False
        finally:
            if watcher_task is not None and not watcher_task.done():
                watcher_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher_task
