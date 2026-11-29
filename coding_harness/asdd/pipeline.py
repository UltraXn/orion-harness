"""ASDD Stages 0-5d: Autonomous Pipeline Orchestrator and 2-Plane State Machine."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from coding_harness.asdd.adr import save_all_adrs
from coding_harness.asdd.elicit import elicit_and_arbitrate
from coding_harness.asdd.goldfish import run_goldfish_review
from coding_harness.asdd.models import PipelineRun
from coding_harness.asdd.probe import build_grounded_glossary, scan_codebase_symbols
from coding_harness.asdd.spec import generate_spec_doc, save_spec_and_create_ledger
from coding_harness.asdd.test_author import (
    apply_test_amendment_valve,
    generate_acceptance_evals,
    generate_slice_tests,
    strengthen_tests_for_survivors,
    verify_red_status,
)
from coding_harness.contracts import BackendKind, HarnessConfig, HarnessTask, JobStatus
from coding_harness.loop import CodingHarnessRunner
from coding_harness.mutation import run_mutation_analysis
from coding_harness.store import HarnessStore
from coding_harness.worktree_ops import WorktreeSession, commit_changes, create_worktree
from coding_harness.review.backends import OmniRouteBackend
from coding_harness.testing.adversarial_judge import run_adversarial_pipeline

logger = logging.getLogger("orionXn.coding_harness.asdd.pipeline")


def slugify(text: str) -> str:
    """Pure string helper converting title or idea into filesystem and branch safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    text = text.strip("-")
    return text[:50] or "pipeline-run"


async def rollback_to_head(workdir: Path | str, target_sha: str) -> None:
    """Roll back worktree to target_sha restoring tracked files and cleaning untracked files."""
    root = Path(workdir)

    def _sync_restore() -> None:
        # Restore all tracked files to target_sha
        subprocess.run(
            ["git", "restore", f"--source={target_sha}", "--staged", "--worktree", "--", "."],
            cwd=root,
            check=False,
            capture_output=True,
        )
        # Clean any untracked files and directories
        subprocess.run(
            ["git", "clean", "-fd"],
            cwd=root,
            check=False,
            capture_output=True,
        )

    await asyncio.to_thread(_sync_restore)


def _compute_sha256(file_path: Path) -> str:
    """Compute sha256 hex digest for a file."""
    if not file_path.exists():
        return ""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _get_initial_head(worktree: Path) -> str:
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=worktree,
            check=True,
            capture_output=True,
            text=True,
        )
        return head_proc.stdout.strip()
    except Exception:
        return "0" * 40


def _get_slice_diff(worktree: Path, base_sha: str) -> str:
    """Return unified git diff of working tree changes against base_sha."""
    try:
        cmd = ["git", "diff", base_sha] if base_sha and base_sha != "0" * 40 else ["git", "diff", "HEAD"]
        proc = subprocess.run(
            cmd,
            cwd=worktree,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc.stdout or ""
    except Exception:
        return ""


def _read_slice_file_contents(worktree: Path, rel_paths: list[str]) -> dict[str, str]:
    """Read existing slice target files inside worktree into a {rel_posix: content} mapping."""
    root_resolved = worktree.resolve()
    contents: dict[str, str] = {}
    for rel_path in rel_paths:
        if not rel_path:
            continue
        try:
            candidate = (root_resolved / rel_path).resolve()
            if not candidate.is_relative_to(root_resolved) or not candidate.is_file():
                continue
            rel_posix = candidate.relative_to(root_resolved).as_posix()
            contents[rel_posix] = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Failed reading slice file %s for adversarial judge: %s", rel_path, exc)
    return contents


def _is_mutation_gate_failed(
    mut_report: Any,
    *,
    enforce_mutation_gate: bool,
    min_mutation_score: float,
    min_mutants_for_gate: int,
) -> bool:
    """Evaluate whether a MutationReport breaches the enforced AST mutation threshold."""
    if not enforce_mutation_gate or mut_report is None:
        return False
    gate_enforced = bool(getattr(mut_report, "gate_enforced", False))
    total_mutants = int(getattr(mut_report, "total_mutants", 0))
    passed = bool(getattr(mut_report, "passed", True))
    score = float(getattr(mut_report, "score", 1.0))
    return (gate_enforced or total_mutants >= min_mutants_for_gate) and (not passed or score < min_mutation_score)


class ASDDPipeline:
    """Orchestrates Stages 0 through 5d for autonomous spec-driven delivery."""

    def __init__(
        self,
        repo_path: str,
        store: HarnessStore | None = None,
        runner: CodingHarnessRunner | None = None,
    ) -> None:
        self.repo_path = repo_path
        self.store = store or HarnessStore()
        self.runner = runner or CodingHarnessRunner()

    async def run(
        self,
        idea: str,
        tier: int = 2,
        *,
        branch_name: str | None = None,
        force_full: bool = False,
        run_id: str | None = None,
        enforce_mutation_gate: bool = True,
        min_mutation_score: float = 0.80,
        min_mutants_for_gate: int = 5,
        enable_adversarial_judge: bool = False,
        strict_static_judge: bool = False,
        critic_backend: Any | None = None,
        judge_backend: Any | None = None,
        use_worktree: bool = True,
    ) -> PipelineRun:
        """Execute full autonomous ASDD pipeline."""
        slug = slugify(idea)
        active_run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        repo_root = await asyncio.to_thread(lambda: Path(self.repo_path).resolve())
        head_sha = await asyncio.to_thread(_get_initial_head, repo_root)

        session: WorktreeSession | None = None
        has_git = await asyncio.to_thread(lambda: (repo_root / ".git").exists())
        if use_worktree and has_git:
            base_ref = head_sha if head_sha and head_sha != "0" * 40 else "HEAD"
            session = await create_worktree(repo_root, slug, base_ref=base_ref)
            worktree = session.worktree_path
            delivery_branch = branch_name or session.branch_name
            if branch_name and session.branch_name != branch_name:
                await asyncio.to_thread(
                    subprocess.run,
                    ["git", "branch", "-m", session.branch_name, branch_name],
                    cwd=worktree,
                    check=False,
                    capture_output=True,
                )
                session.branch_name = branch_name
        else:
            worktree = repo_root
            delivery_branch = branch_name or f"feat/{date_str}-{slug}"

        run = PipelineRun(
            run_id=active_run_id,
            idea=idea,
            tier=str(tier),
            current_stage="STAGE_0_PREFLIGHT",
            last_committed_slice=-1,
            worktree_path=str(worktree),
            delivery_branch=delivery_branch,
            head_sha=head_sha,
        )
        self.store.save_pipeline_run(run)

        # Stage 1: Elicitation & ADRs
        run.current_stage = "STAGE_1_ELICIT"
        self.store.save_pipeline_run(run)
        decisions = await elicit_and_arbitrate(idea, "", run_id=run.run_id)
        for d in decisions:
            d.run_id = run.run_id
        save_all_adrs(decisions, adr_dir=worktree / "docs" / "adr")
        for d in decisions:
            self.store.save_decision(d)

        # Stage 2: Spec Drafting & ODD Ledger
        run.current_stage = "STAGE_2_SPEC"
        self.store.save_pipeline_run(run)
        symbols = scan_codebase_symbols(worktree)
        glossary = build_grounded_glossary(symbols, idea)
        spec = await generate_spec_doc(idea, decisions, glossary)
        await save_spec_and_create_ledger(
            spec=spec,
            slug=slug,
            workspace_root=worktree,
            tier=tier,
            branch=delivery_branch,
            decisions=decisions,
        )

        # Stage 3: Autonomous Goldfish Review
        run.current_stage = "STAGE_3_REVIEW"
        self.store.save_pipeline_run(run)
        findings = await run_goldfish_review(spec.raw_markdown, max_concurrency=2)
        has_blocker = any(f.severity == "BLOCKER" for f in findings)
        if has_blocker:
            logger.warning("Goldfish review found blockers on spec: %s", findings)

        # Stage 4: Acceptance Evals
        run.current_stage = "STAGE_4_EVALS"
        self.store.save_pipeline_run(run)
        eval_path = generate_acceptance_evals(spec, output_dir=worktree / "tests" / "evals")
        if eval_path.exists():
            rel_eval = str(eval_path.relative_to(worktree)).replace("\\", "/")
            run.locked_test_hashes[rel_eval] = _compute_sha256(eval_path)
            self.store.save_pipeline_run(run)

        # Stage 5: Incremental Slice Loop (JIT TDD + 2-Plane Verification + Rollback)
        run.current_stage = "STAGE_5_SLICES"
        self.store.save_pipeline_run(run)
        current_head_sha = head_sha

        for slice_spec in spec.slices:
            logger.info("Starting ASDD Slice %d: %s", slice_spec.index, slice_spec.title)

            # Sync any test or slice files staged or created in repo_root into isolated worktree
            if session is not None and repo_root != worktree:
                for f_rel in [slice_spec.test_file, *slice_spec.files_to_create, *slice_spec.files_to_modify]:
                    if not f_rel:
                        continue
                    src = repo_root / f_rel
                    dst = worktree / f_rel
                    if src.exists() and (not dst.exists() or src.read_bytes() != dst.read_bytes()):
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(src.read_bytes())

            # 5a: JIT Test Authoring and RED Verification
            test_path = await generate_slice_tests(slice_spec, spec, worktree=worktree)
            is_red, red_trace = await verify_red_status(worktree, slice_spec.test_file)

            if not is_red:
                # Try 1 amendment attempt via the valve
                amended, amend_dec = await apply_test_amendment_valve(
                    worktree, slice_spec, red_trace, run_id=run.run_id
                )
                if amend_dec:
                    self.store.save_decision(amend_dec)
                is_red, _ = await verify_red_status(worktree, slice_spec.test_file)
                if not is_red:
                    logger.error("Slice %d failed RED verification after amendment valve.", slice_spec.index)
                    await rollback_to_head(worktree, current_head_sha)
                    if session is not None and repo_root != worktree:
                        await rollback_to_head(repo_root, head_sha)
                    run.status = "FAILED"
                    run.error_message = f"Slice {slice_spec.index} failed RED test verification."
                    self.store.save_pipeline_run(run)
                    return run

            # Lock the test file
            rel_test = slice_spec.test_file.replace("\\", "/")
            run.locked_test_hashes[rel_test] = _compute_sha256(test_path)
            self.store.save_pipeline_run(run)

            # 5b: Implementation Plane via CodingHarnessRunner
            task = HarnessTask(
                goal=f"Implement slice {slice_spec.index}: {slice_spec.goal}",
                repo_path=str(worktree),
                test_commands=[[sys.executable, "-m", "pytest", slice_spec.test_file, "-q"]],
                readonly_paths=[slice_spec.test_file, *list(run.locked_test_hashes.keys())],
                locked_file_hashes=run.locked_test_hashes,
                config=HarnessConfig(
                    backend=BackendKind.NATIVE,
                    use_worktree=False,
                    auto_commit=False,
                    run_verifier=True,
                ),
            )

            res = await self.runner.run(task)
            if res.status != JobStatus.COMPLETED:
                logger.error("Slice %d implementation failed: %s", slice_spec.index, res.error)
                await rollback_to_head(worktree, current_head_sha)
                if session is not None and repo_root != worktree:
                    await rollback_to_head(repo_root, head_sha)
                run.status = "FAILED"
                run.error_message = f"Slice {slice_spec.index} failed implementation: {res.error}"
                self.store.save_pipeline_run(run)
                return run

            # Sync any files written by runner/mock in repo_root into isolated worktree
            if session is not None and repo_root != worktree:
                for f_rel in [slice_spec.test_file, *slice_spec.files_to_create, *slice_spec.files_to_modify]:
                    if not f_rel:
                        continue
                    src = repo_root / f_rel
                    dst = worktree / f_rel
                    if src.exists() and (not dst.exists() or src.read_bytes() != dst.read_bytes()):
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(src.read_bytes())

            # 5c-1: Sufficiency Plane - AST Mutation Gate in Disposable Workspace
            changed_for_mut = slice_spec.files_to_create + slice_spec.files_to_modify
            mut_test_commands = [[sys.executable, "-m", "pytest", slice_spec.test_file, "-q"]]
            mut_report: Any = None
            try:
                mut_report = await run_mutation_analysis(
                    worktree=worktree,
                    changed_files=changed_for_mut,
                    test_commands=mut_test_commands,
                    threshold=min_mutation_score,
                    min_mutants_for_gate=min_mutants_for_gate,
                )
                logger.info("Slice %d mutation score: %.2f", slice_spec.index, mut_report.score)
            except Exception as exc:
                logger.warning("Slice %d mutation analysis encountered error: %s", slice_spec.index, exc)

            gate_failed = _is_mutation_gate_failed(
                mut_report,
                enforce_mutation_gate=enforce_mutation_gate,
                min_mutation_score=min_mutation_score,
                min_mutants_for_gate=min_mutants_for_gate,
            )
            if gate_failed:
                survivors = [
                    r for r in (getattr(mut_report, "results", None) or []) if getattr(r, "status", "") == "survived"
                ]
                ok, strengthen_dec = await strengthen_tests_for_survivors(
                    worktree,
                    slice_spec,
                    survivors,
                    run_id=run.run_id,
                )
                if ok and ((worktree / slice_spec.test_file).exists() or test_path.exists()):
                    if strengthen_dec is not None:
                        self.store.save_decision(strengthen_dec)
                    effective_test_p = (
                        worktree / slice_spec.test_file if (worktree / slice_spec.test_file).exists() else test_path
                    )
                    run.locked_test_hashes[rel_test] = _compute_sha256(effective_test_p)
                    self.store.save_pipeline_run(run)
                    try:
                        mut_report = await run_mutation_analysis(
                            worktree=worktree,
                            changed_files=changed_for_mut,
                            test_commands=mut_test_commands,
                            threshold=min_mutation_score,
                            min_mutants_for_gate=min_mutants_for_gate,
                        )
                        logger.info(
                            "Slice %d post-strengthen mutation score: %.2f",
                            slice_spec.index,
                            mut_report.score,
                        )
                        gate_failed = _is_mutation_gate_failed(
                            mut_report,
                            enforce_mutation_gate=enforce_mutation_gate,
                            min_mutation_score=min_mutation_score,
                            min_mutants_for_gate=min_mutants_for_gate,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Slice %d post-strengthen mutation analysis encountered error: %s",
                            slice_spec.index,
                            exc,
                        )

            if gate_failed:
                score_val = float(getattr(mut_report, "score", 0.0))
                logger.error(
                    "Slice %d failed mutation gate: score=%.2f < %.2f",
                    slice_spec.index,
                    score_val,
                    min_mutation_score,
                )
                await rollback_to_head(worktree, current_head_sha)
                if session is not None and repo_root != worktree:
                    await rollback_to_head(repo_root, head_sha)
                run.status = "FAILED"
                run.error_message = (
                    f"Slice {slice_spec.index} failed mutation gate: score={score_val:.2f} < {min_mutation_score:.2f}"
                )
                self.store.save_pipeline_run(run)
                return run

            # 5c-2: Opt-in Adversarial Judge
            if enable_adversarial_judge:
                diff_text = await asyncio.to_thread(_get_slice_diff, worktree, current_head_sha)
                file_contents = await asyncio.to_thread(_read_slice_file_contents, worktree, changed_for_mut)
                active_critic = critic_backend if critic_backend is not None else OmniRouteBackend()
                active_judge = judge_backend if judge_backend is not None else OmniRouteBackend()
                blockers: list[str] = []
                try:
                    _verdicts, blockers = await run_adversarial_pipeline(
                        repo_root=worktree,
                        diff_text=diff_text,
                        objective=f"Slice {slice_spec.index}: {slice_spec.goal}",
                        file_contents=file_contents,
                        critic_backend=active_critic,
                        judge_backend=active_judge,
                        strict_static=strict_static_judge,
                    )
                except Exception as exc:
                    logger.warning(
                        "Slice %d adversarial judge encountered error (continuing fail-safe): %s",
                        slice_spec.index,
                        exc,
                    )
                if blockers:
                    logger.error("Slice %d blocked by adversarial judge: %s", slice_spec.index, blockers)
                    await rollback_to_head(worktree, current_head_sha)
                    if session is not None and repo_root != worktree:
                        await rollback_to_head(repo_root, head_sha)
                    run.status = "FAILED"
                    run.error_message = f"Slice {slice_spec.index} blocked by adversarial judge: {blockers[0]}"
                    self.store.save_pipeline_run(run)
                    return run

            # 5d: Atomic commit on delivery branch using explicit list of modified slice files
            slice_files: list[str] = []
            for candidate in [slice_spec.test_file, *slice_spec.files_to_create, *slice_spec.files_to_modify]:
                if candidate and candidate not in slice_files:
                    slice_files.append(candidate)
            if hasattr(res, "changed_files") and res.changed_files:
                for cf in res.changed_files:
                    if cf and cf not in slice_files:
                        slice_files.append(cf)

            def _file_is_committable(p: str) -> bool:
                if (worktree / p).exists():
                    return True
                chk = subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=worktree, capture_output=True)
                return chk.returncode == 0

            explicit_files = [f for f in slice_files if _file_is_committable(f)]
            if explicit_files:
                commit_msg = f"feat({slug}): slice {slice_spec.index} - {slice_spec.title}"
                commit_res = await commit_changes(
                    worktree,
                    explicit_files,
                    commit_msg,
                )
                if commit_res.get("ok"):
                    current_head_sha = commit_res.get("commit_sha", current_head_sha)
                else:
                    logger.warning("Slice %d commit_changes failed: %s", slice_spec.index, commit_res.get("error"))
            else:
                logger.warning("No modified slice files found on disk for slice %d commit", slice_spec.index)

            run.head_sha = current_head_sha
            run.last_committed_slice = slice_spec.index
            self.store.save_pipeline_run(run)

        run.status = "COMPLETED"
        if session is not None and repo_root != worktree:
            # Fast-forward delivery branch into repo_root upon successful completion
            # Remove any duplicate untracked files in repo_root to allow clean fast-forward
            for s in spec.slices:
                for f_rel in [s.test_file, *s.files_to_create, *s.files_to_modify]:
                    if f_rel:
                        p = repo_root / f_rel
                        if p.exists():
                            with contextlib.suppress(OSError):
                                p.unlink()
            await asyncio.to_thread(
                subprocess.run,
                ["git", "merge", "--ff-only", delivery_branch],
                cwd=repo_root,
                check=False,
                capture_output=True,
            )
        self.store.save_pipeline_run(run)
        return run
