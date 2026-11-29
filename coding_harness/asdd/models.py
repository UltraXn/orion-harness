"""Data models for Autonomous Spec-Driven Development (ASDD) pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class SliceSpec:
    """Specification of an incremental implementation slice (< 400 LOC)."""

    index: int
    title: str
    goal: str
    files_to_create: list[str]
    files_to_modify: list[str]
    test_file: str
    estimated_loc: int
    dependencies: list[int] = field(default_factory=list)


@dataclass
class SpecDoc:
    """Consolidated specification document produced by ASDD Stage 2."""

    title: str
    goals: list[str]
    non_goals: list[str]
    glossary: dict[str, str]
    contracts: list[str]
    gherkin_scenarios: list[str]
    observability_signals: list[str]
    slices: list[SliceSpec]
    raw_markdown: str


@dataclass
class GoldfishFinding:
    """Finding emitted by one of the 4 Goldfish review lenses."""

    lens: str
    severity: str
    file_path: str
    line_range: str
    finding: str
    recommendation: str
    action: str


@dataclass
class Decision:
    """Architecture decision record extracted during Stage 1 or review."""

    decision_id: str
    run_id: str
    question: str
    options: list[str]
    selected_option: str
    rationale: str
    arbiter_status: str
    needs_review: bool
    adr_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class PipelineRun:
    """State cursor and lifecycle metadata of an autonomous pipeline run."""

    run_id: str
    idea: str
    tier: str
    current_stage: str
    last_committed_slice: int
    worktree_path: str
    delivery_branch: str
    head_sha: str
    locked_test_hashes: dict[str, str] = field(default_factory=dict)
    status: str = "IN_PROGRESS"
    error_message: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
