"""Standalone CLI entrypoint for the OrionXn Coding Harness."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .banner import print_banner
from .contracts import (
    BackendKind,
    HarnessConfig,
    HarnessEvent,
    HarnessTask,
    JobStatus,
)
from .loop import CodingHarnessRunner
from .safety import SecurityViolationError, _is_lethal_command_text, redact_secrets
from .tools_adapter import format_run_result_dict, validate_base_ref, validate_model_override


def _configure_windows_utf8() -> None:
    if sys.platform.startswith("win"):
        with contextlib.suppress(Exception):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        with contextlib.suppress(Exception):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for `python -m coding_harness.cli`."""
    parser = argparse.ArgumentParser(
        prog="coding_harness.cli",
        description="Run the OrionXn Coding Harness in an isolated worktree with verification.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--goal", default=None, type=str, help="Detailed coding goal or task description.")
    mode_group.add_argument(
        "--idea", default=None, type=str, help="High-level feature idea to run through the ASDD pipeline."
    )
    mode_group.add_argument(
        "--resume", default=None, type=str, help="Run ID of an interrupted ASDD pipeline run to resume."
    )

    parser.add_argument(
        "--tier",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="ODD complexity tier (1, 2, or 3, default: 2).",
    )
    parser.add_argument(
        "--force-full",
        action="store_true",
        help="Force full ASDD pipeline execution even for low complexity/Tier 1 ideas.",
    )
    parser.add_argument("--repo", default=".", type=str, help="Path to target git repository (default: .).")
    parser.add_argument(
        "--backend",
        default=BackendKind.NATIVE.value,
        choices=[kind.value for kind in BackendKind],
        help="Execution backend (default: native).",
    )
    parser.add_argument("--model", default=None, type=str, help="Optional model override for backend execution.")
    parser.add_argument("--base-ref", default="HEAD", type=str, help="Base git ref for worktree creation.")
    parser.add_argument(
        "--target-file",
        dest="target_files",
        action="append",
        default=[],
        help="Target relative file path (can be specified multiple times).",
    )
    parser.add_argument(
        "--no-worktree",
        action="store_true",
        help="Run directly inside --repo instead of creating an isolated git worktree.",
    )
    parser.add_argument(
        "--auto-commit",
        action="store_true",
        help="Auto-commit verified changes in the worktree branch when complete.",
    )
    parser.add_argument(
        "--no-verifier",
        action="store_true",
        help="Skip post-run verification checks.",
    )
    parser.add_argument(
        "--ai-review",
        action="store_true",
        help="Run optional AI diff review during post-run verification.",
    )
    parser.add_argument(
        "--mutation-gate",
        action="store_true",
        help="Enforce AST mutation score gate during post-run verification.",
    )
    parser.add_argument(
        "--min-mutation-score",
        type=float,
        default=0.80,
        help="Minimum AST mutation score threshold in [0.0, 1.0] (default: 0.80).",
    )
    parser.add_argument(
        "--adversarial-judge",
        action="store_true",
        help="Run adversarial critic and skeptical judge red-test verification.",
    )
    parser.add_argument(
        "--strict-static",
        action="store_true",
        help="Treat confirmed_static adversarial judge findings as blocking.",
    )
    parser.add_argument(
        "--max-iterations",
        default=25,
        type=int,
        help="Maximum iterations for the native agent loop (1..25, default: 25).",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit final result as JSON to stdout and suppress stderr progress streaming.",
    )
    parser.add_argument(
        "--no-banner",
        action="store_true",
        help="Suppress the OrionXn logo banner printed to stderr in human mode.",
    )
    return parser


def _emit_error(message: str, *, json_output: bool) -> None:
    redacted = redact_secrets(message)
    if json_output:
        print(json.dumps({"ok": False, "status": JobStatus.FAILED.value, "error": redacted}, ensure_ascii=False))
    else:
        print(f"Error: {redacted}", file=sys.stderr)


def _print_human_summary(payload: dict[str, Any]) -> None:
    print(f"Status: {payload['status']} (backend={payload['backend']}, job_id={payload['job_id']})")
    if payload.get("branch_name"):
        print(f"Branch: {payload['branch_name']}")
    changed = payload.get("changed_files") or []
    print(f"Changed files ({len(changed)}): {', '.join(changed) if changed else 'none'}")
    verification = payload.get("verification")
    if isinstance(verification, dict):
        print(
            f"Verification: passed={verification.get('passed')} "
            f"(judgment_day={verification.get('judgment_day_verdict')})"
        )
    if payload.get("commit_sha"):
        print(f"Commit: {payload['commit_sha']}")
    if payload.get("summary"):
        print(f"Summary: {payload['summary']}")
    if payload.get("error"):
        print(f"Error: {payload['error']}")


async def run_cli(argv: Sequence[str] | None = None, *, runner: CodingHarnessRunner | None = None) -> int:
    """Parse CLI arguments, execute the coding harness runner, and return exit code (0=completed, 1=other)."""
    _configure_windows_utf8()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    json_output = bool(args.json_output)
    if not json_output and not bool(args.no_banner):
        print_banner(file=sys.stderr)

    min_mutation_score = float(args.min_mutation_score)
    if not math.isfinite(min_mutation_score) or not (0.0 <= min_mutation_score <= 1.0):
        _emit_error(
            f"min_mutation_score must be finite and in [0.0, 1.0] (got {args.min_mutation_score!r})",
            json_output=json_output,
        )
        return 1

    if args.idea:
        clean_idea = str(args.idea).strip()
        if not clean_idea:
            _emit_error("--idea must be a non-empty string", json_output=json_output)
            return 1
        if _is_lethal_command_text(clean_idea):
            _emit_error("Idea blocked by lethal-command guardrail", json_output=json_output)
            return 1

        from .asdd.pipeline import ASDDPipeline

        resolved_repo = await asyncio.to_thread(lambda: str(Path(args.repo).resolve()))
        pipeline = ASDDPipeline(repo_path=resolved_repo)
        try:
            run = await pipeline.run(
                idea=clean_idea,
                tier=args.tier,
                force_full=bool(args.force_full),
                min_mutation_score=min_mutation_score,
                enable_adversarial_judge=bool(args.adversarial_judge),
                strict_static_judge=bool(args.strict_static),
            )
        except Exception as exc:
            _emit_error(f"Pipeline error: {exc}", json_output=json_output)
            return 1

        if json_output:
            print(
                json.dumps(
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
                    indent=2,
                )
            )
        else:
            print(
                f"ASDD Pipeline {run.status}: run_id={run.run_id}, branch={run.delivery_branch}, head={run.head_sha[:8]}"
            )
        return 0 if run.status == "COMPLETED" else 1

    if args.resume:
        from .asdd.pipeline import ASDDPipeline
        from .store import HarnessStore

        store = HarnessStore()
        resolved_repo = await asyncio.to_thread(lambda: str(Path(args.repo).resolve()))
        ok, msg, run = store.validate_resume_preconditions(args.resume.strip(), resolved_repo)
        if not ok or run is None:
            _emit_error(f"Cannot resume pipeline {args.resume}: {msg}", json_output=json_output)
            return 1

        pipeline = ASDDPipeline(repo_path=resolved_repo, store=store)
        try:
            run = await pipeline.run(
                idea=run.idea,
                tier=int(run.tier),
                force_full=bool(args.force_full),
                run_id=run.run_id,
                min_mutation_score=min_mutation_score,
                enable_adversarial_judge=bool(args.adversarial_judge),
                strict_static_judge=bool(args.strict_static),
            )
        except Exception as exc:
            _emit_error(f"Pipeline resume error: {exc}", json_output=json_output)
            return 1

        if json_output:
            print(
                json.dumps(
                    {
                        "ok": run.status == "COMPLETED",
                        "run_id": run.run_id,
                        "status": run.status,
                        "delivery_branch": run.delivery_branch,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"ASDD Pipeline Resumed {run.status}: run_id={run.run_id}")
        return 0 if run.status == "COMPLETED" else 1

    goal = str(args.goal or "").strip()
    if not goal:
        _emit_error("--goal must be a non-empty string", json_output=json_output)
        return 1
    if _is_lethal_command_text(goal):
        _emit_error("Goal blocked by lethal-command guardrail", json_output=json_output)
        return 1

    try:
        base_ref = validate_base_ref(args.base_ref)
        clean_model = validate_model_override(args.model)
        resolved_repo = await asyncio.to_thread(lambda: str(Path(args.repo).resolve()))
        cfg = HarnessConfig(
            backend=BackendKind(args.backend),
            max_iterations=args.max_iterations,
            model_override=clean_model,
            use_worktree=not bool(args.no_worktree),
            auto_commit=bool(args.auto_commit),
            run_verifier=not bool(args.no_verifier),
            run_ai_review=bool(args.ai_review),
            run_mutation_gate=bool(args.mutation_gate),
            min_mutation_score=min_mutation_score,
            run_adversarial_judge=bool(args.adversarial_judge),
            strict_static_judge=bool(args.strict_static),
        )
        task = HarnessTask(
            goal=goal,
            repo_path=resolved_repo,
            base_ref=base_ref,
            target_files=[str(p) for p in args.target_files if str(p).strip()],
            permission_level=0,
            requester_id=0,
            config=cfg,
        )
    except (ValueError, SecurityViolationError, OSError) as exc:
        _emit_error(str(exc), json_output=json_output)
        return 1

    def _on_event(event: HarnessEvent) -> None:
        if json_output:
            return
        msg = redact_secrets(event.message)
        print(f"[{event.kind.value} step={event.step}] {msg}", file=sys.stderr, flush=True)

    active_runner = runner or CodingHarnessRunner()
    try:
        result = await active_runner.run(task, on_event=_on_event)
    except Exception as exc:
        _emit_error(f"{type(exc).__name__}: {exc}", json_output=json_output)
        return 1

    payload = format_run_result_dict(result)
    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_human_summary(payload)

    return 0 if result.status == JobStatus.COMPLETED else 1


def main(argv: Sequence[str] | None = None) -> Any:
    """CLI entrypoint; supports synchronous execution or coroutine when awaited in async tests."""
    _configure_windows_utf8()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        return run_cli(argv)
    return asyncio.run(run_cli(argv))


if __name__ == "__main__":
    raise SystemExit(main())
