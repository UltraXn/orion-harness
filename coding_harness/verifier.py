from __future__ import annotations

import asyncio
import hashlib
import os
import py_compile
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .contracts import (
    HarnessConfig,
    HarnessTask,
    VerificationCheck,
    VerificationReport,
)
from .safety import (
    SecurityViolationError,
    is_readonly_or_config_path,
    redact_secrets,
    run_safe_subprocess,
    safe_workspace_path,
    scrub_env,
)

# Inline markers that make Judgment Day skip a finding (see scripts/judgment_day.py).
_JD_SUPPRESSION_RE = re.compile(r"#\s*(?:nosec|safe-sql|noasyncblock)\b", re.IGNORECASE)

_TIME_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds)\b", re.IGNORECASE)
_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_WIN_TEMP_RE = re.compile(
    r"[A-Za-z]:[/\\][^\s:\"']*?[/\\]Temp[/\\](?:pytest-of-[^/\\]+[/\\]pytest-\d+(?:[/\\][^/\\\s:\"']+)?|tmp[A-Za-z0-9_-]+|[^\s/\\]+)",
    re.IGNORECASE,
)
_POSIX_TEMP_RE = re.compile(
    r"/(?:private/)?(?:var/folders/[^\s/]+/[^\s/]+/T|var/tmp|tmp)/(?:pytest-of-[^/\s]+/pytest-\d+(?:/[^/\s:\"']+)?|tmp[A-Za-z0-9_-]+|[^\s/]+)"
)
_TMP_TOKEN_RE = re.compile(r"\b(?:pytest-\d+|tmp[A-Za-z0-9_-]{5,})\b")
_WS_RE = re.compile(r"\s+")
_DIAGNOSTIC_LINE_RE = re.compile(
    r"^(?:E\s+|AssertionError|SyntaxError|TypeError|NameError|ImportError|"
    r"AttributeError|ValueError|RuntimeError|\[CRITICAL\]|\[WARNING\])"
)


def _venv_python_candidates(root: Path) -> tuple[Path, ...]:
    win = root / ".venv" / "Scripts" / "python.exe"
    posix = root / ".venv" / "bin" / "python"
    return (win, posix) if os.name == "nt" else (posix, win)


def resolve_python_executable(workdir: Path) -> str:
    """Resolve the repository virtual environment Python interpreter, falling back to sys.executable."""
    root = Path(workdir).resolve()
    candidates: list[Path] = list(_venv_python_candidates(root))

    if root.parent.name == ".worktrees":
        repo_root = root.parent.parent
        candidates.extend(_venv_python_candidates(repo_root))

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return sys.executable


def _normalize_error_line(line: str) -> str:
    cleaned = _TIME_RE.sub("<TIME>", line)
    cleaned = _HEX_ADDR_RE.sub("0x<ADDR>", cleaned)
    cleaned = _WIN_TEMP_RE.sub("<TMP>", cleaned)
    cleaned = _POSIX_TEMP_RE.sub("<TMP>", cleaned)
    cleaned = _TMP_TOKEN_RE.sub("<TMP>", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def compute_error_signature(checks: Sequence[VerificationCheck]) -> str | None:
    """Compute a deterministic 12-hex signature across failed checks, or None if all passed."""
    failed = [chk for chk in checks if not chk.passed]
    if not failed:
        return None

    parts: list[str] = []
    for chk in failed:
        combined = f"{chk.summary}\n{chk.details}"
        non_empty = [ln.strip() for ln in combined.splitlines() if ln.strip()]
        head = non_empty[:5]
        diagnostics = [ln for ln in non_empty if _DIAGNOSTIC_LINE_RE.match(ln)][:5]
        tail = non_empty[-5:]

        selected: list[str] = []
        seen_norm: set[str] = set()
        for raw_ln in (*head, *diagnostics, *tail):
            norm_ln = _normalize_error_line(raw_ln)
            if norm_ln and norm_ln not in seen_norm:
                seen_norm.add(norm_ln)
                selected.append(norm_ln)

        parts.append(f"{chk.name}:{chk.returncode}")
        parts.extend(selected)

    payload = "\n".join(parts).encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:12]


def _is_test_rel_path(rel: Path) -> bool:
    parts = rel.parts
    if parts[0] == "tests" or "tests" in parts[:-1]:
        return True
    name = parts[-1]
    return name == "conftest.py" or name.endswith("_test.py") or (len(parts) == 1 and name.startswith("test_"))


def _is_non_test_source_py(rel_posix: str) -> bool:
    p = Path(rel_posix)
    if p.suffix != ".py":
        return False
    if _is_test_rel_path(p):
        return False
    return not is_readonly_or_config_path(p)


def discover_related_tests(workdir: Path, changed_files: Sequence[str]) -> list[str]:
    """Discover existing pytest files corresponding to changed files inside workdir."""
    from coding_harness.testing import diff_mutation as diff_mutation_mod

    root = Path(workdir).resolve()
    discovered: set[str] = set()
    non_test_sources: list[str] = []

    for raw_path in changed_files:
        try:
            resolved = safe_workspace_path(root, raw_path)
        except SecurityViolationError:
            continue

        rel = resolved.relative_to(root)
        rel_posix = rel.as_posix()

        if rel.suffix != ".py":
            continue

        if _is_test_rel_path(rel):
            if rel.name.startswith("test_") and resolved.is_file():
                discovered.add(rel_posix)
            continue

        stem = rel.stem
        candidate_rels = [f"tests/test_{stem}.py"]
        if len(rel.parts) >= 2:
            parent = rel.parts[-2]
            candidate_rels.append(f"tests/test_{parent}_{stem}.py")
            joined_parents = "_".join(rel.parts[:-1])
            if joined_parents != parent:
                candidate_rels.append(f"tests/test_{joined_parents}_{stem}.py")

        for cand_rel in candidate_rels:
            try:
                cand_resolved = safe_workspace_path(root, cand_rel)
            except SecurityViolationError:
                continue
            if cand_resolved.is_file():
                discovered.add(cand_resolved.relative_to(root).as_posix())

        non_test_sources.append(rel_posix)

    if non_test_sources:
        bot_map = diff_mutation_mod.discover_bot_tests_by_file(root, non_test_sources)
        for candidates in bot_map.values():
            for cand_rel in candidates:
                try:
                    cand_resolved = safe_workspace_path(root, cand_rel)
                except SecurityViolationError:
                    continue
                if cand_resolved.is_file():
                    discovered.add(cand_resolved.relative_to(root).as_posix())

    return sorted(discovered)


def _filter_existing_py_files(workdir: Path, py_files: Sequence[str]) -> tuple[Path, list[Path], list[str]]:
    root = Path(workdir).resolve()
    resolved_files: list[Path] = []
    rel_files: list[str] = []
    seen: set[str] = set()

    for raw_path in py_files:
        resolved = safe_workspace_path(root, raw_path)
        rel_posix = resolved.relative_to(root).as_posix()
        if rel_posix in seen:
            continue
        if resolved.is_file() and resolved.suffix == ".py":
            seen.add(rel_posix)
            resolved_files.append(resolved)
            rel_files.append(rel_posix)

    return root, resolved_files, rel_files


def _filter_worktree_changed_files(workdir: Path, changed_files: Sequence[str]) -> tuple[list[str], list[str]]:
    root = Path(workdir).resolve()
    all_rel: list[str] = []
    existing_py: list[str] = []
    seen_all: set[str] = set()

    for raw_path in changed_files:
        resolved = safe_workspace_path(root, raw_path)
        rel_posix = resolved.relative_to(root).as_posix()
        if rel_posix not in seen_all:
            seen_all.add(rel_posix)
            all_rel.append(rel_posix)
        if resolved.is_file() and resolved.suffix == ".py" and rel_posix not in existing_py:
            existing_py.append(rel_posix)

    return all_rel, existing_py


def _sync_py_compile(workdir: Path, py_files: Sequence[str]) -> VerificationCheck:
    start = time.monotonic()
    _, resolved_files, rel_files = _filter_existing_py_files(workdir, py_files)
    if not resolved_files:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        return VerificationCheck(
            name="py_compile",
            passed=True,
            returncode=0,
            summary="No existing Python files to compile (skipped)",
            details="",
            duration_ms=elapsed_ms,
        )

    errors: list[str] = []
    for path, rel in zip(resolved_files, rel_files):
        try:
            py_compile.compile(str(path), doraise=True)
        except (py_compile.PyCompileError, OSError) as exc:
            errors.append(f"{rel}: {redact_secrets(str(exc))}")

    elapsed_ms = (time.monotonic() - start) * 1000.0
    if errors:
        return VerificationCheck(
            name="py_compile",
            passed=False,
            returncode=1,
            summary=f"py_compile failed for {len(errors)} file(s)",
            details="\n".join(errors),
            duration_ms=elapsed_ms,
        )

    return VerificationCheck(
        name="py_compile",
        passed=True,
        returncode=0,
        summary=f"Compiled {len(rel_files)} Python file(s) cleanly",
        details="",
        duration_ms=elapsed_ms,
    )


async def check_py_compile(workdir: Path, py_files: Sequence[str]) -> VerificationCheck:
    """Compile existing changed Python files in a worker thread without blocking the event loop."""
    return await asyncio.to_thread(_sync_py_compile, workdir, py_files)


def _combine_output(stdout: str, stderr: str) -> str:
    chunks = [part for part in (stdout.strip(), stderr.strip()) if part]
    return "\n".join(chunks)


def _last_non_empty_line(text: str, default: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else default


def _first_non_empty_line(text: str, default: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else default


async def check_ruff(
    workdir: Path,
    py_files: Sequence[str],
    *,
    timeout: float = 60.0,
    cancel_event: asyncio.Event | None = None,
) -> VerificationCheck:
    """Run ruff check on existing changed Python files via run_safe_subprocess."""
    start = time.monotonic()
    root, _, rel_files = await asyncio.to_thread(_filter_existing_py_files, workdir, py_files)
    if not rel_files:
        return VerificationCheck(
            name="ruff",
            passed=True,
            returncode=0,
            summary="No existing Python files to lint with ruff (skipped)",
            details="",
            duration_ms=(time.monotonic() - start) * 1000.0,
        )

    py_exe = await asyncio.to_thread(resolve_python_executable, root)
    argv = [py_exe, "-m", "ruff", "check", "--", *rel_files]

    try:
        rc, stdout, stderr, _ = await run_safe_subprocess(
            argv,
            cwd=root,
            timeout=timeout,
            validate=True,
            cancel_event=cancel_event,
        )
    except TimeoutError as exc:
        return VerificationCheck(
            name="ruff",
            passed=False,
            returncode=-1,
            summary=f"ruff timed out after {timeout}s",
            details=redact_secrets(str(exc)),
            duration_ms=(time.monotonic() - start) * 1000.0,
        )

    combined = _combine_output(stdout, stderr)
    elapsed_ms = (time.monotonic() - start) * 1000.0
    if rc == 0:
        return VerificationCheck(
            name="ruff",
            passed=True,
            returncode=0,
            summary=f"ruff passed for {len(rel_files)} file(s)",
            details=combined,
            duration_ms=elapsed_ms,
        )

    summary = _first_non_empty_line(combined, f"ruff failed with exit code {rc}")
    return VerificationCheck(
        name="ruff",
        passed=False,
        returncode=rc,
        summary=redact_secrets(summary),
        details=combined,
        duration_ms=elapsed_ms,
    )


def _rewrite_test_command(cmd: Sequence[str], py_exe: str) -> list[str]:
    args = list(cmd)
    if not args:
        return args
    head_name = Path(args[0]).name.lower()
    if args[0].lower() in ("pytest", "pytest.exe") or head_name in ("pytest", "pytest.exe"):
        return [py_exe, "-m", "pytest", *args[1:]]
    if args[0].lower() in ("python", "python3", "python.exe"):
        return [py_exe, *args[1:]]
    return args


async def _run_pytest_command(
    root: Path,
    argv: Sequence[str],
    name: str,
    timeout: float,
    cancel_event: asyncio.Event | None,
) -> VerificationCheck:
    start = time.monotonic()
    try:
        rc, stdout, stderr, _ = await run_safe_subprocess(
            argv,
            cwd=root,
            timeout=timeout,
            validate=True,
            cancel_event=cancel_event,
        )
    except TimeoutError as exc:
        return VerificationCheck(
            name=name,
            passed=False,
            returncode=-1,
            summary=f"{name} timed out after {timeout}s",
            details=redact_secrets(str(exc)),
            duration_ms=(time.monotonic() - start) * 1000.0,
        )

    combined = _combine_output(stdout, stderr)
    elapsed_ms = (time.monotonic() - start) * 1000.0
    default_msg = "pytest passed" if rc == 0 else f"pytest failed with exit code {rc}"
    summary = _last_non_empty_line(stdout or combined, default_msg)
    return VerificationCheck(
        name=name,
        passed=(rc == 0),
        returncode=rc,
        summary=redact_secrets(summary),
        details=combined,
        duration_ms=elapsed_ms,
    )


async def check_locked_tests(
    workdir: Path,
    locked_file_hashes: dict[str, str],
) -> VerificationCheck:
    """Verify that none of the locked test or config files have been modified or deleted."""
    if not locked_file_hashes:
        return VerificationCheck(
            name="locked_tests",
            passed=True,
            returncode=0,
            summary="No locked tests configured",
            details="No locked_file_hashes provided.",
            duration_ms=0.0,
        )

    start = time.monotonic()
    root = await asyncio.to_thread(lambda: Path(workdir).resolve())

    def _sync_check() -> tuple[bool, list[str]]:
        mismatches: list[str] = []
        for rel_path, expected_hash in locked_file_hashes.items():
            file_path = root / rel_path
            if not file_path.exists():
                mismatches.append(f"Missing locked file: {rel_path}")
                continue
            actual_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                mismatches.append(f"Hash mismatch for {rel_path}: expected {expected_hash[:8]}, got {actual_hash[:8]}")
        return len(mismatches) == 0, mismatches

    passed, mismatches = await asyncio.to_thread(_sync_check)
    elapsed_ms = (time.monotonic() - start) * 1000.0
    summary = (
        f"All {len(locked_file_hashes)} locked files verified"
        if passed
        else f"{len(mismatches)} locked file(s) corrupted or missing"
    )
    return VerificationCheck(
        name="locked_tests",
        passed=passed,
        returncode=0 if passed else 1,
        summary=summary,
        details="\n".join(mismatches) if mismatches else "All locked file hashes match.",
        duration_ms=elapsed_ms,
    )


async def check_pytest(
    workdir: Path,
    *,
    test_commands: Sequence[Sequence[str]] = (),
    changed_files: Sequence[str] = (),
    timeout: float = 120.0,
    cancel_event: asyncio.Event | None = None,
) -> list[VerificationCheck]:
    """Run explicit test_commands or auto-discovered pytest files inside workdir."""
    root = await asyncio.to_thread(lambda: Path(workdir).resolve())
    py_exe = await asyncio.to_thread(resolve_python_executable, root)

    if test_commands:
        checks: list[VerificationCheck] = []
        total = len(test_commands)
        for idx, raw_cmd in enumerate(test_commands):
            cmd = _rewrite_test_command(raw_cmd, py_exe)
            chk_name = "pytest" if total == 1 else f"pytest:{idx + 1}"
            chk = await _run_pytest_command(root, cmd, chk_name, timeout, cancel_event)
            checks.append(chk)
        return checks

    tests = await asyncio.to_thread(discover_related_tests, root, changed_files)
    if not tests:
        return [
            VerificationCheck(
                name="pytest",
                passed=True,
                returncode=0,
                summary="No matching tests found for changed files (skipped)",
                details="",
                duration_ms=0.0,
            )
        ]

    argv = [py_exe, "-m", "pytest", "-q", "--", *tests]
    return [await _run_pytest_command(root, argv, "pytest", timeout, cancel_event)]


def _sync_judgment_day(workdir: Path, changed_files: Sequence[str], strict: bool) -> tuple[VerificationCheck, str]:
    from coding_harness import judgment_day as jd_module

    start = time.monotonic()
    root, resolved_files, _ = _filter_existing_py_files(workdir, changed_files)
    if not resolved_files:
        return (
            VerificationCheck(
                name="judgment_day",
                passed=True,
                returncode=0,
                summary="No existing Python files to audit with Judgment Day (skipped)",
                details="",
                duration_ms=(time.monotonic() - start) * 1000.0,
            ),
            "SKIPPED",
        )

    auditor = jd_module.JudgmentDayAuditor(workspace_root=root, strict_mode=strict)
    # The secret baseline must come from the host checkout: a copy inside the
    # worktree is editable by the agent and could whitelist its own findings.
    auditor.baseline_path = jd_module.WORKSPACE_ROOT / jd_module.BASELINE_REL_PATH
    res: dict[str, Any] = auditor.run_audit(resolved_files)
    elapsed_ms = (time.monotonic() - start) * 1000.0

    passed = bool(res.get("passed", False))
    verdict = str(res.get("verdict", "UNKNOWN"))
    findings = res.get("findings") or []

    detail_lines: list[str] = []
    for item in findings:
        severity = getattr(item, "severity", "INFO")
        if severity == "BASELINE":
            continue
        lens = getattr(item, "lens", "Unknown")
        file_path = getattr(item, "file_path", "")
        line = getattr(item, "line", 0)
        rule = getattr(item, "rule", "")
        message = getattr(item, "message", "")
        rule_part = f" ({rule})" if rule else ""
        detail_lines.append(f"[{severity}] {lens} {file_path}:{line}{rule_part}: {message}")

    summary = (
        f"Judgment Day {verdict} "
        f"(files={res.get('files_scanned', len(resolved_files))}, "
        f"critical={res.get('critical_count', 0)}, "
        f"warning={res.get('warning_count', 0)})"
    )
    return (
        VerificationCheck(
            name="judgment_day",
            passed=passed,
            returncode=0 if passed else 1,
            summary=summary,
            details=redact_secrets("\n".join(detail_lines)),
            duration_ms=elapsed_ms,
        ),
        verdict,
    )


def _count_suppressions(text: str) -> int:
    return len(_JD_SUPPRESSION_RE.findall(text))


def _sync_suppression_guard(workdir: Path, py_files: Sequence[str]) -> VerificationCheck:
    start = time.monotonic()
    root, resolved_files, rel_files = _filter_existing_py_files(workdir, py_files)
    if not (root / ".git").exists():
        return VerificationCheck(
            name="suppression_guard",
            passed=True,
            returncode=0,
            summary="Not a git workspace: no baseline to compare suppressions against (skipped)",
            duration_ms=(time.monotonic() - start) * 1000.0,
        )

    offenders: list[str] = []
    for resolved, rel in zip(resolved_files, rel_files):
        current = _count_suppressions(resolved.read_text(encoding="utf-8", errors="replace"))
        if current == 0:
            continue
        head = subprocess.run(
            ["git", "show", f"HEAD:{rel}"],
            cwd=str(root),
            env=scrub_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        previous = _count_suppressions(head.stdout) if head.returncode == 0 else 0
        if current > previous:
            offenders.append(f"{rel}: {current - previous} new suppression marker(s)")

    elapsed_ms = (time.monotonic() - start) * 1000.0
    if offenders:
        return VerificationCheck(
            name="suppression_guard",
            passed=False,
            returncode=1,
            summary=f"Agent added Judgment Day suppression markers in {len(offenders)} file(s)",
            details="\n".join(offenders),
            duration_ms=elapsed_ms,
        )
    return VerificationCheck(
        name="suppression_guard",
        passed=True,
        returncode=0,
        summary="No new Judgment Day suppression markers",
        duration_ms=elapsed_ms,
    )


async def check_suppression_guard(workdir: Path, py_files: Sequence[str]) -> VerificationCheck:
    """Fail when changed files gain `# nosec` / `# safe-sql` / `# noasyncblock` markers vs HEAD."""
    return await asyncio.to_thread(_sync_suppression_guard, workdir, py_files)


async def check_judgment_day(
    workdir: Path,
    changed_files: Sequence[str],
    *,
    strict: bool = True,
) -> tuple[VerificationCheck, str]:
    """Run Judgment Day 3-lens static audit on existing changed Python files."""
    return await asyncio.to_thread(_sync_judgment_day, workdir, changed_files, strict)


async def check_ai_review(workdir: Path, diff_text: str) -> tuple[VerificationCheck, bool]:
    """Run optional AI diff review in fail-safe mode without crashing if backend is unreachable."""
    start = time.monotonic()
    if not diff_text.strip():
        return (
            VerificationCheck(
                name="ai_review",
                passed=True,
                returncode=0,
                summary="Empty diff (AI review skipped)",
                details="",
                duration_ms=(time.monotonic() - start) * 1000.0,
            ),
            False,
        )

    try:
        from coding_harness.review import runner as ai_runner

        res = await ai_runner.run_review(repo_root=Path(workdir), diff_text=diff_text)
    except Exception as exc:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        err_text = redact_secrets(f"{type(exc).__name__}: {exc}")
        return (
            VerificationCheck(
                name="ai_review",
                passed=True,
                returncode=0,
                summary=f"AI review unavailable (non-blocking): {err_text}",
                details=err_text,
                duration_ms=elapsed_ms,
            ),
            False,
        )

    elapsed_ms = (time.monotonic() - start) * 1000.0
    has_blocking = bool(getattr(res, "has_blocking", False))
    counts = dict(getattr(res, "counts", {}) or {})
    findings = list(getattr(res, "findings", []) or [])
    unreviewed = list(getattr(res, "unreviewed_files", []) or [])

    detail_lines: list[str] = []
    for finding in findings:
        sev = getattr(finding, "severity", "minor")
        fpath = getattr(finding, "file_path", getattr(finding, "file", ""))
        line = getattr(finding, "line", getattr(finding, "line_start", 0))
        msg = getattr(finding, "message", getattr(finding, "body", str(finding)))
        detail_lines.append(f"[{sev}] {fpath}:{line}: {msg}")
    if unreviewed:
        detail_lines.append(f"Unreviewed files: {', '.join(unreviewed)}")

    if has_blocking:
        summary = (
            f"AI review found blocking issues (critical={counts.get('critical', 0)}, major={counts.get('major', 0)})"
        )
        passed = False
        returncode = 1
    elif unreviewed:
        summary = f"AI review completed with {len(unreviewed)} unreviewed file(s) (non-blocking)"
        passed = True
        returncode = 0
    else:
        summary = f"AI review passed (minor={counts.get('minor', 0)}, nit={counts.get('nit', 0)})"
        passed = True
        returncode = 0

    return (
        VerificationCheck(
            name="ai_review",
            passed=passed,
            returncode=returncode,
            summary=redact_secrets(summary),
            details=redact_secrets("\n".join(detail_lines)),
            duration_ms=elapsed_ms,
        ),
        has_blocking,
    )


async def check_diff_mutation(
    workdir: Path,
    changed_files: Sequence[str],
    *,
    diff_text: str = "",
    test_commands: Sequence[Sequence[str]] = (),
    min_mutation_score: float = 0.80,
    min_mutants_for_gate: int = 5,
    timeout_per_mutant: float = 15.0,
    max_workers: int = 6,
) -> tuple[VerificationCheck, float | None]:
    """Run diff-scoped AST mutation analysis on existing non-test Python files."""
    from . import mutation as mutation_mod

    start = time.monotonic()
    root, _, rel_files = await asyncio.to_thread(_filter_existing_py_files, workdir, changed_files)
    non_test_py = [rel for rel in rel_files if _is_non_test_source_py(rel)]
    if not non_test_py:
        return (
            VerificationCheck(
                name="diff_mutation",
                passed=True,
                returncode=0,
                summary="No non-test Python files to mutate (skipped)",
                details="",
                duration_ms=(time.monotonic() - start) * 1000.0,
            ),
            None,
        )

    effective_commands: list[list[str]]
    if test_commands:
        effective_commands = [list(cmd) for cmd in test_commands]
    else:
        discovered = await asyncio.to_thread(discover_related_tests, root, non_test_py)
        if discovered:
            py_exe = await asyncio.to_thread(resolve_python_executable, root)
            effective_commands = [[py_exe, "-m", "pytest", "-q", *discovered]]
        else:
            effective_commands = []

    report = await mutation_mod.run_mutation_analysis(
        root,
        non_test_py,
        effective_commands,
        timeout_per_mutant=timeout_per_mutant,
        max_workers=max_workers,
        diff_text=diff_text,
        threshold=min_mutation_score,
        min_mutants_for_gate=min_mutants_for_gate,
    )
    elapsed_ms = (time.monotonic() - start) * 1000.0

    detail_lines: list[str] = []
    for res in getattr(report, "results", []) or []:
        if getattr(res, "status", "") == "survived":
            err = f" ({res.error_message})" if getattr(res, "error_message", None) else ""
            detail_lines.append(f"[SURVIVED] {res.file_path}:{res.line_no} {res.operator} {res.mutant_id}{err}")

    if report.gate_enforced and not report.passed:
        passed = False
        returncode = 1
        summary = (
            f"Diff mutation gate failed: score={report.score:.2%} < {report.threshold:.2%} "
            f"(killed={report.killed_mutants}, timeout={report.timeout_mutants}, "
            f"survived={report.survived_mutants}, total={report.total_mutants})"
        )
    elif report.total_mutants == 0:
        passed = True
        returncode = 0
        summary = "Diff mutation produced 0 mutants (skipped)"
    elif not report.gate_enforced:
        passed = True
        returncode = 0
        summary = (
            f"Diff mutation informational (below gate min={min_mutants_for_gate}): "
            f"score={report.score:.2%} (killed={report.killed_mutants}, "
            f"survived={report.survived_mutants}, total={report.total_mutants})"
        )
    else:
        passed = True
        returncode = 0
        summary = (
            f"Diff mutation gate passed: score={report.score:.2%} >= {report.threshold:.2%} "
            f"(killed={report.killed_mutants}, timeout={report.timeout_mutants}, "
            f"survived={report.survived_mutants}, total={report.total_mutants})"
        )

    return (
        VerificationCheck(
            name="diff_mutation",
            passed=passed,
            returncode=returncode,
            summary=redact_secrets(summary),
            details=redact_secrets("\n".join(detail_lines)),
            duration_ms=elapsed_ms,
        ),
        report.score,
    )


async def check_adversarial_judge(
    workdir: Path,
    diff_text: str,
    changed_files: Sequence[str],
    *,
    objective: str = "",
    strict_static: bool = False,
    critic_backend: Any | None = None,
    judge_backend: Any | None = None,
) -> tuple[VerificationCheck, bool]:
    """Run adversarial critics + clean-room skeptical judge in fail-safe mode."""
    start = time.monotonic()
    if not diff_text.strip():
        return (
            VerificationCheck(
                name="adversarial_judge",
                passed=True,
                returncode=0,
                summary="Empty diff (adversarial judge skipped)",
                details="",
                duration_ms=(time.monotonic() - start) * 1000.0,
            ),
            False,
        )

    root, resolved_files, rel_files = await asyncio.to_thread(_filter_existing_py_files, workdir, changed_files)
    source_pairs = [(res, rel) for res, rel in zip(resolved_files, rel_files) if _is_non_test_source_py(rel)]
    if not source_pairs:
        return (
            VerificationCheck(
                name="adversarial_judge",
                passed=True,
                returncode=0,
                summary="No existing non-test Python files for adversarial judge (skipped)",
                details="",
                duration_ms=(time.monotonic() - start) * 1000.0,
            ),
            False,
        )

    def _read_sources() -> dict[str, str]:
        return {rel: res.read_text(encoding="utf-8", errors="replace") for res, rel in source_pairs}

    file_contents = await asyncio.to_thread(_read_sources)

    try:
        from coding_harness.review import backends as ai_backends
        from coding_harness.testing import adversarial_judge as adv_judge_mod

        effective_critic = critic_backend if critic_backend is not None else ai_backends.OmniRouteBackend()
        effective_judge = judge_backend if judge_backend is not None else ai_backends.OmniRouteBackend()
        verdicts, blockers = await adv_judge_mod.run_adversarial_pipeline(
            root,
            diff_text=diff_text,
            objective=objective,
            file_contents=file_contents,
            critic_backend=effective_critic,
            judge_backend=effective_judge,
            strict_static=strict_static,
        )
    except Exception as exc:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        err_text = redact_secrets(f"{type(exc).__name__}: {exc}")
        return (
            VerificationCheck(
                name="adversarial_judge",
                passed=True,
                returncode=0,
                summary=f"Adversarial judge unavailable (non-blocking): {err_text}",
                details=err_text,
                duration_ms=elapsed_ms,
            ),
            False,
        )

    elapsed_ms = (time.monotonic() - start) * 1000.0
    detail_lines: list[str] = []
    for verdict in verdicts:
        finding = verdict.finding
        detail_lines.append(
            f"[{verdict.status}] ({finding.severity}) {finding.file}:{finding.line_start}-{finding.line_end} "
            f"{finding.title} — {verdict.skeptical_reason}"
        )

    blocking = bool(blockers)
    if blocking:
        summary = f"Adversarial judge blocked ({len(blockers)} blocking issue(s), {len(verdicts)} finding(s))"
        passed = False
        returncode = 1
    else:
        summary = f"Adversarial judge passed ({len(verdicts)} finding(s), 0 blocking)"
        passed = True
        returncode = 0

    return (
        VerificationCheck(
            name="adversarial_judge",
            passed=passed,
            returncode=returncode,
            summary=redact_secrets(summary),
            details=redact_secrets("\n".join(detail_lines)),
            duration_ms=elapsed_ms,
        ),
        blocking,
    )


def _is_cancelled(cancel_event: asyncio.Event | None) -> bool:
    return cancel_event is not None and cancel_event.is_set()


def _cancelled_check() -> VerificationCheck:
    return VerificationCheck(
        name="cancelled",
        passed=False,
        returncode=-1,
        summary="Verification aborted by cancel_event",
    )


def _build_report(
    checks: list[VerificationCheck],
    all_rel: list[str],
    jd_verdict: str,
    ai_review_blocking: bool,
    mutation_score: float | None = None,
    adversarial_blocking: bool = False,
) -> VerificationReport:
    passed = all(chk.passed for chk in checks) and not ai_review_blocking and not adversarial_blocking
    return VerificationReport(
        passed=passed,
        checks=checks,
        changed_files=all_rel,
        judgment_day_verdict=jd_verdict,
        ai_review_blocking=ai_review_blocking,
        error_signature=compute_error_signature(checks),
        mutation_score=mutation_score,
        adversarial_blocking=adversarial_blocking,
    )


async def verify_worktree(
    workdir: Path,
    changed_files: Sequence[str],
    *,
    task: HarnessTask | None = None,
    config: HarnessConfig | None = None,
    diff_text: str = "",
    cancel_event: asyncio.Event | None = None,
) -> VerificationReport:
    """Run the full post-edit verification pipeline against an isolated worktree."""
    effective_config = config or (task.config if task is not None else HarnessConfig())
    effective_test_commands = task.test_commands if task is not None else ()

    all_rel, existing_py = await asyncio.to_thread(_filter_worktree_changed_files, workdir, changed_files)

    checks: list[VerificationCheck] = []
    jd_verdict = "SKIPPED"
    ai_review_blocking = False
    mutation_score: float | None = None
    adversarial_blocking = False

    if _is_cancelled(cancel_event):
        checks.append(_cancelled_check())
        return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)

    checks.append(await check_py_compile(workdir, existing_py))
    if _is_cancelled(cancel_event):
        checks.append(_cancelled_check())
        return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)

    checks.append(
        await check_ruff(
            workdir,
            existing_py,
            timeout=effective_config.tool_timeout_secs,
            cancel_event=cancel_event,
        )
    )
    if _is_cancelled(cancel_event):
        checks.append(_cancelled_check())
        return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)

    guard_chk = await check_suppression_guard(workdir, existing_py)
    checks.append(guard_chk)

    jd_chk, jd_verdict = await check_judgment_day(workdir, existing_py, strict=True)
    checks.append(jd_chk)
    if _is_cancelled(cancel_event):
        checks.append(_cancelled_check())
        return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)

    locked_hashes = getattr(task, "locked_file_hashes", None) or {}
    if locked_hashes:
        locked_chk_pre = await check_locked_tests(workdir, locked_hashes)
        checks.append(locked_chk_pre)
        if not locked_chk_pre.passed:
            return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)

    # Security gate: Do not run pytest on host environment if static security checks failed.
    if jd_chk.passed and guard_chk.passed:
        pytest_checks = await check_pytest(
            workdir,
            test_commands=effective_test_commands,
            changed_files=all_rel,
            timeout=effective_config.cmd_timeout_secs,
            cancel_event=cancel_event,
        )
        checks.extend(pytest_checks)
        if _is_cancelled(cancel_event):
            checks.append(_cancelled_check())
            return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)

        if locked_hashes:
            locked_chk_post = await check_locked_tests(workdir, locked_hashes)
            if not locked_chk_post.passed:
                checks.append(locked_chk_post)
                return _build_report(
                    checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking
                )

        if all(chk.passed for chk in pytest_checks):
            if effective_config.run_mutation_gate:
                mut_chk, mutation_score = await check_diff_mutation(
                    workdir,
                    all_rel,
                    diff_text=diff_text,
                    test_commands=effective_test_commands,
                    min_mutation_score=effective_config.min_mutation_score,
                    min_mutants_for_gate=effective_config.min_mutants_for_gate,
                )
                checks.append(mut_chk)
                if _is_cancelled(cancel_event):
                    checks.append(_cancelled_check())
                    return _build_report(
                        checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking
                    )

            if effective_config.run_adversarial_judge:
                adv_chk, adversarial_blocking = await check_adversarial_judge(
                    workdir,
                    diff_text,
                    all_rel,
                    objective=task.goal if task is not None else "",
                    strict_static=effective_config.strict_static_judge,
                )
                checks.append(adv_chk)
                if _is_cancelled(cancel_event):
                    checks.append(_cancelled_check())
                    return _build_report(
                        checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking
                    )

    if effective_config.run_ai_review and diff_text.strip():
        ai_chk, ai_review_blocking = await check_ai_review(workdir, diff_text)
        checks.append(ai_chk)

    return _build_report(checks, all_rel, jd_verdict, ai_review_blocking, mutation_score, adversarial_blocking)


def _build_odd_receipts(report: VerificationReport) -> dict[str, dict[str, str]]:
    receipts: dict[str, dict[str, str]] = {}

    pytest_checks = [c for c in report.checks if c.name == "pytest" or c.name.startswith("pytest:")]
    if pytest_checks:
        py_ok = all(c.passed for c in pytest_checks)
        py_summary = "; ".join(c.summary.replace("|", "/") for c in pytest_checks)[:140]
        receipts["Suite de Tests"] = {
            "resultado": py_summary or ("Tests passed" if py_ok else "Tests failed"),
            "estado": "✅ APROBADO" if py_ok else "❌ FALLO",
        }

    compile_chk = next((c for c in report.checks if c.name == "py_compile"), None)
    if compile_chk is not None:
        receipts["Integridad AST"] = {
            "resultado": compile_chk.summary.replace("|", "/"),
            "estado": "✅ APROBADO" if compile_chk.passed else "❌ FALLO",
        }

    jd_chk = next((c for c in report.checks if c.name == "judgment_day"), None)
    if jd_chk is not None:
        receipts["Judgment Day 3-Lens"] = {
            "resultado": f"{report.judgment_day_verdict} — {jd_chk.summary.replace('|', '/')}"[:140],
            "estado": "✅ APROBADO" if jd_chk.passed else "❌ FALLO",
        }

    mut_chk = next((c for c in report.checks if c.name == "diff_mutation"), None)
    if mut_chk is not None:
        score_prefix = f"score={report.mutation_score:.2%} — " if report.mutation_score is not None else ""
        receipts["Mutación AST"] = {
            "resultado": f"{score_prefix}{mut_chk.summary.replace('|', '/')}"[:140],
            "estado": "✅ APROBADO" if mut_chk.passed else "❌ FALLO",
        }

    adv_chk = next((c for c in report.checks if c.name == "adversarial_judge"), None)
    if adv_chk is not None:
        receipts["Juez Adversario"] = {
            "resultado": adv_chk.summary.replace("|", "/")[:140],
            "estado": "✅ APROBADO" if (adv_chk.passed and not report.adversarial_blocking) else "❌ FALLO",
        }

    return receipts


def _sync_stamp_odd_receipts(workdir: Path, ledger_path: Path, report: VerificationReport) -> bool:
    try:
        ledger = Path(ledger_path)
        if not ledger.exists() or not ledger.is_file():
            return False

        from coding_harness import odd as odd_module

        receipts = _build_odd_receipts(report)
        if not receipts:
            return False

        engine = odd_module.ODDEngine(workspace_root=Path(workdir))
        engine.stamp_receipts(ledger, receipts)
        return True
    except Exception:
        return False


async def stamp_odd_receipts(workdir: Path, ledger_path: Path, report: VerificationReport) -> bool:
    """Stamp VerificationReport evidence into an ODD markdown ledger without failing fatally."""
    return await asyncio.to_thread(_sync_stamp_odd_receipts, workdir, ledger_path, report)
