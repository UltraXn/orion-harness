from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class BackendKind(str, Enum):
    """Supported execution backends for the coding harness."""

    NATIVE = "native"
    OPENCODE = "opencode"
    PI = "pi"
    CLAUDE_CODE = "claude_code"


class JobStatus(str, Enum):
    """Lifecycle states for a coding harness run."""

    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"
    DOOM_LOOP = "doom_loop"


class EventKind(str, Enum):
    """Structured event types emitted during harness execution."""

    STEP_START = "step_start"
    THOUGHT = "thought"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    VERIFY_RESULT = "verify_result"
    REVIEW_RESULT = "review_result"
    CHECKPOINT = "checkpoint"
    STATUS_CHANGE = "status_change"
    ERROR = "error"
    DONE = "done"


@dataclass
class HarnessEvent:
    """Single telemetry/progress event emitted by a coding harness backend."""

    kind: EventKind
    step: int
    message: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _require_int_in_range(name: str, value: Any, *, min_value: int, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (got {value!r})")
    if value < min_value or (max_value is not None and value > max_value):
        bound = f"[{min_value}, {max_value}]" if max_value is not None else f">= {min_value}"
        raise ValueError(f"{name} must be {bound} (got {value})")
    return value


def _require_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a positive finite number (got {value!r})")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite (got {value!r})")
    return fval


def _require_unit_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0] (got {value!r})")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0] (got {value!r})")
    return fval


@dataclass
class HarnessConfig:
    """Configuration bounds and execution toggles for a harness run."""

    backend: BackendKind = BackendKind.NATIVE
    max_iterations: int = 25
    max_doom_repeats: int = 3
    max_same_error_retries: int = 2
    tool_timeout_secs: float = 60.0
    cmd_timeout_secs: float = 120.0
    run_timeout_secs: float = 600.0
    forced_provider: str | None = "omniroute"
    model_override: str | None = None
    use_worktree: bool = True
    auto_commit: bool = False
    run_verifier: bool = True
    run_ai_review: bool = False
    run_mutation_gate: bool = False
    min_mutation_score: float = 0.80
    min_mutants_for_gate: int = 5
    run_adversarial_judge: bool = False
    strict_static_judge: bool = False
    db_path: str | None = None
    external_cli_bin: str | None = None
    max_output_chars: int = 12000

    def __post_init__(self) -> None:
        if not isinstance(self.backend, BackendKind):
            self.backend = BackendKind(self.backend)
        self.max_iterations = _require_int_in_range("max_iterations", self.max_iterations, min_value=1, max_value=25)
        self.max_doom_repeats = _require_int_in_range("max_doom_repeats", self.max_doom_repeats, min_value=2)
        self.max_same_error_retries = _require_int_in_range(
            "max_same_error_retries", self.max_same_error_retries, min_value=1
        )
        self.tool_timeout_secs = _require_positive_float("tool_timeout_secs", self.tool_timeout_secs)
        self.cmd_timeout_secs = _require_positive_float("cmd_timeout_secs", self.cmd_timeout_secs)
        self.run_timeout_secs = _require_positive_float("run_timeout_secs", self.run_timeout_secs)
        self.min_mutation_score = _require_unit_float("min_mutation_score", self.min_mutation_score)
        self.min_mutants_for_gate = _require_int_in_range(
            "min_mutants_for_gate", self.min_mutants_for_gate, min_value=1
        )
        self.max_output_chars = _require_int_in_range("max_output_chars", self.max_output_chars, min_value=256)


@dataclass
class HarnessTask:
    """Task specification handed to a coding harness backend."""

    goal: str
    repo_path: str
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    base_ref: str = "HEAD"
    target_files: list[str] = field(default_factory=list)
    test_commands: list[list[str]] = field(default_factory=list)
    readonly_paths: list[str] = field(default_factory=list)
    locked_file_hashes: dict[str, str] = field(default_factory=dict)
    permission_level: int = 0
    requester_id: int = 0
    config: HarnessConfig = field(default_factory=HarnessConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError("HarnessTask.goal must be a non-empty string")
        if not isinstance(self.repo_path, str) or not self.repo_path.strip():
            raise ValueError("HarnessTask.repo_path must be a non-empty string")
        if isinstance(self.permission_level, bool) or not isinstance(self.permission_level, int):
            raise ValueError(f"HarnessTask.permission_level must be an int (got {self.permission_level!r})")
        if isinstance(self.test_commands, str | bytes) or not isinstance(self.test_commands, list):
            raise ValueError("test_commands must be a list of argv lists, not a shell string")
        for idx, cmd in enumerate(self.test_commands):
            if (
                isinstance(cmd, str | bytes)
                or not isinstance(cmd, list)
                or not cmd
                or not all(isinstance(arg, str) for arg in cmd)
            ):
                raise ValueError(
                    f"test_commands[{idx}] must be a non-empty list[str] argv sequence, not a shell string"
                )


@dataclass
class ToolCallRecord:
    """Normalized record of a model-requested tool invocation."""

    tool_call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """Outcome of a single tool invocation."""

    tool_call_id: str
    name: str
    ok: bool
    output: str
    error: str | None = None
    duration_ms: float = 0.0
    truncated: bool = False


@dataclass
class VerificationCheck:
    """Single automated check executed during post-edit verification."""

    name: str
    passed: bool
    returncode: int
    summary: str
    details: str = ""
    duration_ms: float = 0.0


@dataclass
class VerificationReport:
    """Aggregated verification, Judgment Day, and AI review report."""

    passed: bool
    checks: list[VerificationCheck] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    judgment_day_verdict: str = "SKIPPED"
    ai_review_blocking: bool = False
    error_signature: str | None = None
    mutation_score: float | None = None
    adversarial_blocking: bool = False


@dataclass
class HarnessRunResult:
    """Final result returned by a coding harness execution."""

    task_id: str
    status: JobStatus
    backend: BackendKind
    branch_name: str | None = None
    worktree_path: str | None = None
    summary: str = ""
    diff: str = ""
    changed_files: list[str] = field(default_factory=list)
    iterations_used: int = 0
    verification: VerificationReport | None = None
    commit_sha: str | None = None
    error: str | None = None
    events_count: int = 0
    duration_secs: float = 0.0


EventCallback = Callable[[HarnessEvent], Awaitable[None] | None]


@runtime_checkable
class CodingBackend(Protocol):
    """Protocol implemented by native and external CLI coding backends."""

    kind: BackendKind

    async def is_available(self) -> tuple[bool, str]:
        """Return whether the backend is usable in the current environment."""
        ...

    async def execute(
        self,
        task: HarnessTask,
        workdir: Path,
        on_event: EventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessRunResult:
        """Execute a coding task inside the isolated working directory."""
        ...


@dataclass
class MutantResult:
    """Outcome of a single AST mutation test."""

    mutant_id: str
    file_path: str
    line_no: int
    operator: str
    status: str
    error_message: str | None = None


@dataclass
class MutationReport:
    """Consolidated report of AST mutation testing for a slice or run."""

    total_mutants: int
    killed_mutants: int
    survived_mutants: int
    timeout_mutants: int
    score: float
    results: list[MutantResult] = field(default_factory=list)
    gate_enforced: bool = False
    passed: bool = True
    threshold: float = 0.80
