"""ASDD Stage 6: Pipeline Delivery Report, Observability and ODD Receipts."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from coding_harness.asdd.models import Decision, GoldfishFinding, PipelineRun, SpecDoc
from coding_harness.contracts import MutationReport
from coding_harness.odd import ODDEngine

logger = logging.getLogger("orionXn.coding_harness.asdd.report")


def format_pipeline_report(
    run: PipelineRun,
    spec: SpecDoc | None = None,
    decisions: list[Decision] | None = None,
    mutation_reports: dict[int, MutationReport] | None = None,
    goldfish_findings: list[GoldfishFinding] | None = None,
) -> str:
    """Format full ASDD pipeline execution and verification report in Markdown."""
    lines: list[str] = [
        f"# ASDD Pipeline Delivery Report: {run.idea}",
        "",
        "## Executive Summary",
        "",
        f"- **Run ID:** `{run.run_id}`",
        f"- **Status:** **{run.status}**",
        f"- **Tier:** {run.tier}",
        f"- **Delivery Branch:** `{run.delivery_branch}`",
        f"- **Head SHA:** `{run.head_sha}`",
        f"- **Last Committed Slice:** {run.last_committed_slice}",
        f"- **Updated At:** {run.updated_at}",
    ]

    if run.error_message:
        lines.extend(["", f"> [!CAUTION]\n> **Pipeline Terminated Early:** {run.error_message}"])

    lines.extend(["", "## Architectural Decisions (Stage 1)", ""])
    if decisions:
        lines.extend(
            [
                "| Decision ID | Question | Selected Option | Status | ADR Document |",
                "|---|---|---|---|---|",
            ]
        )
        for d in decisions:
            adr_link = f"[{d.adr_path}]({d.adr_path})" if d.adr_path else "N/A"
            lines.append(
                f"| `{d.decision_id}` | {d.question} | **{d.selected_option}** | {d.arbiter_status} | {adr_link} |"
            )
    else:
        lines.append("- No architectural decisions recorded.")

    lines.extend(["", "## Goldfish Multi-Lens Review (Stage 3)", ""])
    if goldfish_findings:
        lines.extend(
            [
                "| Lens | Severity | Line Range | Finding | Action |",
                "|---|---|---|---|---|",
            ]
        )
        for f in goldfish_findings:
            lines.append(f"| `{f.lens}` | {f.severity} | {f.line_range} | {f.finding} | {f.action} |")
    else:
        lines.append("- No blocking findings reported by the 4 Goldfish review lenses.")

    lines.extend(["", "## Slices Execution and Sufficiency Mutation (Stage 5)", ""])
    if spec and spec.slices:
        lines.extend(
            [
                "| Slice | Title | Test File | Mutation Score | Status |",
                "|---|---|---|---|---|",
            ]
        )
        for s in spec.slices:
            mut_score = "N/A"
            if mutation_reports and s.index in mutation_reports:
                mut_rep = mutation_reports[s.index]
                mut_score = f"Score: {mut_rep.score:.2f} ({mut_rep.killed_mutants}/{mut_rep.total_mutants} killed)"
            status = "PASSED" if s.index <= run.last_committed_slice else "PENDING / FAILED"
            lines.append(f"| Slice {s.index} | {s.title} | `{s.test_file}` | {mut_score} | {status} |")
    else:
        lines.append("- No slices configured.")

    lines.extend(
        [
            "",
            "## Delivery & Verification Notes",
            "",
            "- Changes are isolated on the delivery branch with atomic, verified commits.",
            "- In accordance with the Orion federation protocol, zero automated production push or merge has been performed.",
            "- Review the commits and run pre-flight checks before merging into main.",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


def save_pipeline_report(report_md: str, run_id: str, output_dir: Path | str) -> Path:
    """Save pipeline report markdown file to output_dir with LF and UTF-8."""
    out_dir = Path(output_dir)
    os.makedirs(out_dir, exist_ok=True)

    filename = f"asdd_report_{run_id}.md"
    file_path = out_dir / filename
    file_path.write_text(report_md, encoding="utf-8", newline="\n")
    return file_path


def stamp_odd_pipeline_receipts(
    ledger_path: Path,
    run: PipelineRun,
    receipts: dict[str, dict[str, str]],
    workspace_root: Path | str,
) -> str:
    """Stamp verified receipts into the ODD ledger file."""
    odd_engine = ODDEngine(workspace_root=Path(workspace_root))
    return odd_engine.stamp_receipts(ledger_path=ledger_path, receipts=receipts)


def emit_pipeline_telemetry(
    run: PipelineRun,
    duration_secs: float,
    total_slices: int,
    passed_slices: int,
) -> None:
    """Emit telemetry span for ASDD pipeline run."""
    try:
        import telemetry

        with telemetry.span(
            "asdd",
            "pipeline_run",
            run_id=run.run_id,
            status=run.status,
            tier=run.tier,
            duration_secs=duration_secs,
            total_slices=total_slices,
            passed_slices=passed_slices,
            last_committed_slice=run.last_committed_slice,
        ):
            pass
    except Exception as exc:
        logger.debug("Failed to emit ASDD pipeline telemetry: %s", exc)
