"""ASDD Stage 2: Technical Specification Generator and ODD Ledger Integration."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from coding_harness.asdd._llm import call_structured_llm
from coding_harness.asdd.models import Decision, SliceSpec, SpecDoc
from coding_harness.odd import ODDEngine

logger = logging.getLogger("orionXn.coding_harness.asdd.spec")


@runtime_checkable
class HumanReviewNotifier(Protocol):
    """Protocol for notifying humans when decisions require human review."""

    async def notify_review_needed(self, decision: Decision) -> None:
        """Deliver a notification for an unconfirmed decision."""
        ...


def format_spec_markdown(spec: SpecDoc) -> str:
    """Format SpecDoc into standard markdown specification matching SDD guidelines."""
    lines: list[str] = [
        f"# {spec.title}",
        "",
        "## Goals",
        "",
    ]
    for g in spec.goals:
        lines.append(f"- {g}")
    if not spec.goals:
        lines.append("- No explicit goals defined.")

    lines.extend(["", "## Non-Goals", ""])
    for ng in spec.non_goals:
        lines.append(f"- {ng}")
    if not spec.non_goals:
        lines.append("- No explicit non-goals defined.")

    lines.extend(["", "## Domain Glossary", ""])
    if spec.glossary:
        for term, definition in spec.glossary.items():
            lines.append(f"- **{term}**: {definition}")
    else:
        lines.append("- No domain terms defined.")

    lines.extend(["", "## Architecture Contracts & Invariants", ""])
    for contract in spec.contracts:
        lines.append(f"- {contract}")
    if not spec.contracts:
        lines.append("- Standard invariants apply.")

    lines.extend(["", "## Implementation Slices (< 400 LOC)", ""])
    for s in spec.slices:
        lines.extend(
            [
                f"### Slice {s.index}: {s.title}",
                "",
                f"- **Goal:** {s.goal}",
                f"- **Estimated LOC:** ~{s.estimated_loc}",
                f"- **Files to create:** {', '.join(s.files_to_create) or 'None'}",
                f"- **Files to modify:** {', '.join(s.files_to_modify) or 'None'}",
                f"- **Test file:** `{s.test_file}`",
                f"- **Dependencies:** {s.dependencies}",
                "",
            ]
        )
    if not spec.slices:
        lines.append("No slices defined.")

    lines.extend(["", "## Acceptance Criteria & Gherkin Scenarios", ""])
    for scenario in spec.gherkin_scenarios:
        lines.append(f"```gherkin\n{scenario}\n```\n")
    if not spec.gherkin_scenarios:
        lines.append("- Standard test suite assertions apply.")

    lines.extend(["", "## Observability Signals", ""])
    for sig in spec.observability_signals:
        lines.append(f"- `{sig}`")
    if not spec.observability_signals:
        lines.append("- Standard logging and error reporting.")

    return "\n".join(lines).rstrip() + "\n"


async def generate_spec_doc(
    idea: str,
    decisions: list[Decision],
    glossary: dict[str, str],
    *,
    max_slices: int = 15,
) -> SpecDoc:
    """Generate a structured SpecDoc using LLM inference with decisions and grounded domain context."""
    system_prompt = (
        "You are a Principal Software Architect drafting a Spec-Driven Development (SDD) technical specification. "
        "Decompose the feature into clear goals, non-goals, architectural contracts, Gherkin scenarios, "
        "observability signals, and strictly scoped implementation slices (< 400 LOC per slice). "
        "Return strict JSON matching the schema: "
        "{"
        '"title": str, '
        '"goals": [str], '
        '"non_goals": [str], '
        '"contracts": [str], '
        '"gherkin_scenarios": [str], '
        '"observability_signals": [str], '
        '"slices": [{"index": int, "title": str, "goal": str, "files_to_create": [str], "files_to_modify": [str], "test_file": str, "estimated_loc": int, "dependencies": [int]}]'
        "}"
    )

    decisions_summary = "\n".join(
        f"- Q: {d.question} -> Selected: {d.selected_option} (Rationale: {d.rationale})" for d in decisions
    )
    glossary_summary = "\n".join(f"- {term}: {defn}" for term, defn in glossary.items())

    user_prompt = (
        f"Feature Idea:\n{idea}\n\n"
        f"Architectural Decisions:\n{decisions_summary or 'None'}\n\n"
        f"Domain Glossary:\n{glossary_summary or 'None'}\n\n"
        f"Draft the specification ensuring at most {max_slices} slices and < 400 LOC per slice."
    )

    try:
        res = await call_structured_llm(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as exc:
        logger.warning("Failed to generate spec doc via LLM: %s; using fallback.", exc)
        res = {
            "title": f"Specification for {idea[:40]}",
            "goals": [idea],
            "non_goals": [],
            "contracts": ["Strict TDD enforcement"],
            "gherkin_scenarios": [f"Scenario: {idea}"],
            "observability_signals": ["pipeline_run_duration_seconds"],
            "slices": [
                {
                    "index": 0,
                    "title": "Initial Implementation",
                    "goal": idea,
                    "files_to_create": [],
                    "files_to_modify": [],
                    "test_file": "tests/test_initial.py",
                    "estimated_loc": 200,
                    "dependencies": [],
                }
            ],
        }

    if not isinstance(res, dict):
        raise ValueError(f"Expected dict response from LLM, got: {type(res)}")

    raw_slices = res.get("slices") or []
    parsed_slices: list[SliceSpec] = []
    for s in raw_slices:
        if isinstance(s, dict):
            loc = min(int(s.get("estimated_loc", 200)), 390)
            parsed_slices.append(
                SliceSpec(
                    index=int(s.get("index", len(parsed_slices))),
                    title=str(s.get("title", f"Slice {len(parsed_slices)}")),
                    goal=str(s.get("goal", "")),
                    files_to_create=[str(f) for f in s.get("files_to_create", [])],
                    files_to_modify=[str(f) for f in s.get("files_to_modify", [])],
                    test_file=str(s.get("test_file", "tests/test_slice.py")),
                    estimated_loc=loc,
                    dependencies=[int(dep) for dep in s.get("dependencies", [])],
                )
            )

    spec = SpecDoc(
        title=str(res.get("title", f"Specification for {idea[:40]}")),
        goals=[str(g) for g in res.get("goals", [])],
        non_goals=[str(ng) for ng in res.get("non_goals", [])],
        glossary=dict(glossary),
        contracts=[str(c) for c in res.get("contracts", [])],
        gherkin_scenarios=[str(gs) for gs in res.get("gherkin_scenarios", [])],
        observability_signals=[str(os_sig) for os_sig in res.get("observability_signals", [])],
        slices=parsed_slices,
        raw_markdown="",
    )
    spec.raw_markdown = format_spec_markdown(spec)
    return spec


async def save_spec_and_create_ledger(
    spec: SpecDoc,
    slug: str,
    workspace_root: Path | str,
    *,
    tier: int = 2,
    branch: str = "",
    decisions: list[Decision] | None = None,
    review_notifier: HumanReviewNotifier | None = None,
) -> tuple[Path, Path]:
    """Persist spec markdown to docs/specs and create corresponding ODD ledger."""
    root = Path(workspace_root)
    specs_dir = root / "docs" / "specs"
    os.makedirs(specs_dir, exist_ok=True)

    # Process pending human reviews under protocol isolation
    if decisions and review_notifier:
        for d in decisions:
            if d.needs_review:
                try:
                    await review_notifier.notify_review_needed(d)
                except Exception as exc:
                    logger.warning("Failed to notify human review for decision %s: %s", d.decision_id, exc)

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    spec_filename = f"{date_str}-{slug}.md"
    spec_path = specs_dir / spec_filename

    spec_path.write_text(spec.raw_markdown, encoding="utf-8", newline="\n")

    odd_engine = ODDEngine(workspace_root=root)
    ledger_path = odd_engine.create_ledger(feature_name=slug, tier=tier, branch=branch)

    return spec_path, ledger_path
