from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from coding_harness.safety import scrub_env
from coding_harness.review.anchor import ANCHORED, anchor_finding
from coding_harness.review.backends import ReviewBackend
from coding_harness.review.diff import parse_diff
from coding_harness.review.schema import ReviewFinding
from coding_harness.testing.contracts import (
    AdversarialFinding,
    AdversarialLens,
    JudgeVerdict,
    validate_adversarial_finding,
)

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\r?\n?(.*?)\r?\n?```\s*$", re.DOTALL)
_FIXTURE_NOT_FOUND_RE = re.compile(r"fixture ['\"][^'\"]+['\"] not found", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_SEVERITY_RANK: dict[str, int] = {
    "critical": 4,
    "major": 3,
    "minor": 2,
    "nit": 1,
}

_BLOCKING_SEVERITIES = frozenset({"critical", "major"})

_SAFE_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "asyncio",
        "base64",
        "collections",
        "contextlib",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "hashlib",
        "hmac",
        "hypothesis",
        "inspect",
        "io",
        "itertools",
        "json",
        "math",
        "operator",
        "pathlib",
        "pytest",
        "re",
        "statistics",
        "string",
        "time",
        "typing",
        "unittest",
        "uuid",
    }
)

_SAFE_REPO_MODULES: frozenset[str] = frozenset(
    {
        "cogs",
        "compactor",
        "config",
        "deadman_sentinel",
        "deals",
        "identity",
        "inference",
        "memory_engine",
        "mood_engine",
        "navigator",
        "orion_cloud_worker",
        "orion_tools",
        "reminders",
        "research",
        "reviewer",
        "scripts",
        "telemetry",
        "tools",
        "tools_schemas",
        "trading_risk_gateway",
        "views",
    }
)

_BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "aiohttp",
        "builtins",
        "coding_harness",
        "ctypes",
        "fcntl",
        "http",
        "httpx",
        "importlib",
        "marshal",
        "multiprocessing",
        "orion_bridge",
        "os",
        "pickle",
        "pty",
        "requests",
        "shutil",
        "signal",
        "socket",
        "sqlite3",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

_BLOCKED_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "setattr",
        "vars",
    }
)

_BLOCKED_PATH_METHODS: frozenset[str] = frozenset(
    {
        "chmod",
        "chown",
        "hardlink_to",
        "lchmod",
        "makedirs",
        "mkdir",
        "rename",
        "replace",
        "rmdir",
        "rmtree",
        "symlink_to",
        "touch",
        "unlink",
        "write_bytes",
        "write_text",
    }
)

_BLOCKED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__base__",
        "__bases__",
        "__builtins__",
        "__closure__",
        "__code__",
        "__dict__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
    }
)


def _strip_think_and_fences(raw: str) -> str:
    """Remove <think>/<thought> blocks and outer markdown code fences."""
    cleaned = _THINK_RE.sub("", raw).strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _extract_snippet(content: str, line_start: int, line_end: int, context_lines: int = 30) -> str:
    """Extract a 1-indexed line-numbered snippet around [line_start, line_end]."""
    if not content.strip():
        return ""
    lines = content.split("\n")
    start = max(1, line_start - context_lines)
    end = min(len(lines), line_end + context_lines)
    return "\n".join(f"L{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))


def _deterministic_finding_id(lens: str, file_path: str, line_start: int, line_end: int, title: str) -> str:
    key = f"{lens}|{file_path}|{line_start}|{line_end}|{title}"
    return "adv-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _check_open_mode(node: ast.Call, *, is_method: bool) -> str | None:
    """Verify open() or Path.open() only opens files in literal read mode ('r' or 'rb')."""
    for kw in node.keywords:
        if kw.arg is None:
            return "open() with **kwargs is forbidden"
    if any(isinstance(arg, ast.Starred) for arg in node.args):
        return "open() with *args is forbidden"

    mode_expr: ast.expr | None = None
    mode_arg_idx = 0 if is_method else 1
    if len(node.args) > mode_arg_idx:
        mode_expr = node.args[mode_arg_idx]
    else:
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_expr = kw.value
                break

    if mode_expr is not None and not (isinstance(mode_expr, ast.Constant) and mode_expr.value in ("r", "rb")):
        return "open() is allowed only with literal 'r' or 'rb' mode"
    return None


def validate_repro_test_ast(
    test_code: str,
    *,
    extra_allowed_modules: Iterable[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate LLM-generated pytest repro code against a strict AST safety allowlist."""
    if not isinstance(test_code, str) or not test_code.strip():
        return False, ["test_code must be a non-empty string"]

    try:
        tree = ast.parse(test_code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    allowed = (_SAFE_STDLIB_MODULES | _SAFE_REPO_MODULES | set(extra_allowed_modules or ())) - _BLOCKED_MODULES
    reasons: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _BLOCKED_MODULES or top not in allowed:
                    reasons.append(f"Blocked or unallowlisted import: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                reasons.append("Relative imports are forbidden")
            elif not node.module:
                reasons.append("ImportFrom missing module name")
            else:
                top = node.module.split(".", 1)[0]
                if top in _BLOCKED_MODULES or top not in allowed:
                    reasons.append(f"Blocked or unallowlisted import-from: {node.module!r}")
            if any(alias.name == "*" for alias in node.names):
                reasons.append("Wildcard imports ('*') are forbidden")
        elif isinstance(node, ast.Attribute):
            if node.attr in _BLOCKED_DUNDER_ATTRS:
                reasons.append(f"Access to dunder attribute {node.attr!r} is forbidden")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _BLOCKED_CALLS:
                    reasons.append(f"Blocked builtin call: {node.func.id!r}")
                elif node.func.id == "open":
                    err = _check_open_mode(node, is_method=False)
                    if err:
                        reasons.append(err)
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in _BLOCKED_PATH_METHODS:
                    reasons.append(f"Blocked filesystem mutation method: {node.func.attr!r}")
                elif node.func.attr == "open":
                    err = _check_open_mode(node, is_method=True)
                    if err:
                        reasons.append(err)

    return len(reasons) == 0, reasons


def _title_tokens(title: str) -> set[str]:
    return set(_TOKEN_RE.findall(title.lower()))


def _titles_similar(title_a: str, title_b: str) -> bool:
    norm_a = title_a.strip().lower()
    norm_b = title_b.strip().lower()
    if norm_a == norm_b:
        return True
    tok_a = _title_tokens(norm_a)
    tok_b = _title_tokens(norm_b)
    if not tok_a or not tok_b:
        return False
    return (len(tok_a & tok_b) / len(tok_a | tok_b)) >= 0.6


def deduplicate_findings(findings: Sequence[AdversarialFinding]) -> list[AdversarialFinding]:
    """Deduplicate overlapping findings with similar titles, keeping highest severity/confidence."""
    ranked = sorted(
        findings,
        key=lambda f: (-_SEVERITY_RANK.get(f.severity, 0), -f.confidence, f.id),
    )
    kept: list[AdversarialFinding] = []
    for candidate in ranked:
        cand_file = Path(candidate.file).as_posix().lower()
        is_dup = False
        for existing in kept:
            if Path(existing.file).as_posix().lower() != cand_file:
                continue
            overlaps = existing.line_start - 2 <= candidate.line_end and candidate.line_start - 2 <= existing.line_end
            if overlaps and _titles_similar(existing.title, candidate.title):
                is_dup = True
                break
        if not is_dup:
            kept.append(candidate)
    return kept


def _build_critic_prompt(
    lens: AdversarialLens,
    file_contents: Mapping[str, str],
    *,
    diff_text: str,
    objective: str,
) -> str:
    lens_focus = (
        "logic_edge: boundary conditions, off-by-one errors, NaN/inf/None handling, overflow, DST/date edge cases, state machine invariants."
        if lens == "logic_edge"
        else "security_invariant: command/SQL/prompt injection, SSRF/IP bypass, path traversal, RBAC privilege escalation, fail-open auth."
    )
    files_block = "\n\n".join(
        f"=== FILE: {path} ===\n"
        + "\n".join(f"L{idx}: {line}" for idx, line in enumerate(content.split("\n"), start=1))
        for path, content in sorted(file_contents.items())
    )
    diff_section = f"\nDiff:\n{diff_text}\n" if diff_text.strip() else ""
    obj_section = f"\nObjective:\n{objective}\n" if objective.strip() else ""
    return (
        f"You are an adversarial code critic running isolated lens '{lens}'.\n"
        f"Focus exclusively on: {lens_focus}\n"
        f"{obj_section}{diff_section}\n"
        "Target source files:\n"
        f"{files_block}\n\n"
        "Emit ONLY concrete defects as a JSON array (or [] if none). Each item must follow:\n"
        '{"id": "adv-...", "lens": "' + lens + '", "file": "<path>", "line_start": <int>, "line_end": <int>, '
        '"severity": "critical|major|minor|nit", "confidence": <0.0..1.0>, "title": "<short>", '
        '"repro_hypothesis": "<concrete failing input or call>", "why_tests_missed_it": "<gap>", '
        '"evidence": "<exact code line>"}'
    )


def _passes_diff_anchor(
    finding: AdversarialFinding,
    raw_evidence: str | None,
    file_contents: Mapping[str, str],
    diff_hunks_by_file: Mapping[str, list[Any]],
) -> bool:
    """When a diff is present, verify the finding anchors to changed hunks in file_contents."""
    if not diff_hunks_by_file:
        return True
    hunks = diff_hunks_by_file.get(finding.file)
    content = file_contents.get(finding.file)
    if hunks is None or content is None:
        return False

    evidence = (raw_evidence or "").strip()
    if not evidence:
        lines = content.split("\n")
        if 1 <= finding.line_start <= len(lines):
            end_idx = min(finding.line_end, len(lines))
            evidence = "\n".join(lines[finding.line_start - 1 : end_idx]).strip()
    if not evidence:
        return False

    probe = ReviewFinding(
        id=finding.id,
        file=finding.file,
        line_start=finding.line_start,
        line_end=finding.line_end,
        severity=finding.severity,
        category="bug",
        title=finding.title,
        body=finding.repro_hypothesis,
        evidence=evidence,
        confidence=finding.confidence,
        source=finding.lens,
    )
    return anchor_finding(probe, content, hunks) == ANCHORED


async def _run_single_lens(
    lens: AdversarialLens,
    norm_contents: Mapping[str, str],
    critic_backend: ReviewBackend,
    *,
    diff_text: str,
    objective: str,
    diff_hunks_by_file: Mapping[str, list[Any]],
) -> list[AdversarialFinding]:
    prompt = _build_critic_prompt(lens, norm_contents, diff_text=diff_text, objective=objective)
    raw = await critic_backend.generate_review(prompt)
    cleaned = _strip_think_and_fences(raw)
    payload = json.loads(cleaned)
    if isinstance(payload, dict) and isinstance(payload.get("findings"), list):
        items = payload["findings"]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError(f"Critic lens {lens!r} returned unsupported JSON root type {type(payload).__name__}")

    results: list[AdversarialFinding] = []
    for raw_item in items:
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        item.setdefault("lens", lens)
        if isinstance(item.get("file"), str) and item["file"].strip():
            item["file"] = Path(item["file"].strip()).as_posix()
        if not isinstance(item.get("id"), str) or not item["id"].strip():
            item["id"] = _deterministic_finding_id(
                str(item.get("lens", lens)),
                str(item.get("file", "")),
                int(item.get("line_start", 1)) if isinstance(item.get("line_start"), int) else 1,
                int(item.get("line_end", 1)) if isinstance(item.get("line_end"), int) else 1,
                str(item.get("title", "")),
            )
        raw_evidence = item.pop("evidence", None)
        try:
            finding = validate_adversarial_finding(item)
        except ValueError as exc:
            logger.warning("Dropping invalid adversarial finding from %s: %s", lens, exc)
            continue
        if diff_hunks_by_file and not _passes_diff_anchor(
            finding,
            raw_evidence if isinstance(raw_evidence, str) else None,
            norm_contents,
            diff_hunks_by_file,
        ):
            logger.debug(
                "Dropping unanchored adversarial finding %s (%s:%s)", finding.id, finding.file, finding.line_start
            )
            continue
        results.append(finding)
    return results


async def run_adversarial_critics(
    file_contents: Mapping[str, str],
    critic_backend: ReviewBackend,
    *,
    diff_text: str = "",
    objective: str = "",
    lenses: Sequence[AdversarialLens] = ("logic_edge", "security_invariant"),
) -> list[AdversarialFinding]:
    """Run isolated adversarial critic lenses in parallel and deduplicate anchored findings."""
    norm_contents = {Path(k).as_posix(): v for k, v in file_contents.items()}
    diff_hunks_by_file: dict[str, list[Any]] = {}
    if diff_text.strip():
        for fd in parse_diff(diff_text):
            if fd.path:
                diff_hunks_by_file[Path(fd.path).as_posix()] = fd.hunks

    tasks = [
        _run_single_lens(
            lens,
            norm_contents,
            critic_backend,
            diff_text=diff_text,
            objective=objective,
            diff_hunks_by_file=diff_hunks_by_file,
        )
        for lens in lenses
    ]
    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    collected: list[AdversarialFinding] = []
    for lens, outcome in zip(lenses, outcomes):
        if isinstance(outcome, BaseException):
            logger.warning("Adversarial critic lens %r failed: %s", lens, outcome)
            continue
        collected.extend(outcome)
    return deduplicate_findings(collected)


async def run_skeptical_judge(
    finding: AdversarialFinding,
    content: str,
    judge_backend: ReviewBackend,
) -> tuple[Literal["confirmed", "refuted", "unverified"], str]:
    """Run a clean-room skeptical judge with only the claim and a +-30-line code snippet."""
    if not content.strip():
        return "unverified", "Source content is empty; cannot evaluate finding."

    snippet = _extract_snippet(content, finding.line_start, finding.line_end, context_lines=30)
    prompt = (
        "You are a clean-room skeptical code judge for OrionXn.\n"
        "Attempt to REFUTE the following claimed defect using ONLY the code snippet below.\n\n"
        f"File: {finding.file} (lines {finding.line_start}-{finding.line_end})\n"
        f"Severity: {finding.severity}\n"
        f"Title: {finding.title}\n"
        f"Repro hypothesis: {finding.repro_hypothesis}\n\n"
        f"Code snippet:\n{snippet}\n\n"
        "Respond strictly with JSON:\n"
        '{"status": "confirmed" | "refuted", "reason": "<concise justification>"}'
    )
    try:
        raw = await judge_backend.generate_review(prompt)
        data = json.loads(_strip_think_and_fences(raw))
        if isinstance(data, dict):
            status = str(data.get("status", "")).strip().lower()
            reason = str(data.get("reason", "")).strip() or "No reason provided."
            if status == "confirmed":
                return "confirmed", reason
            if status == "refuted":
                return "refuted", reason
        return "unverified", "Judge returned unexpected JSON payload."
    except Exception as exc:
        return "unverified", f"Judge error: {exc}"


def _discover_repo_top_modules(repo_root: Path, finding_file: str) -> set[str]:
    """Collect safe top-level module/package names from repo_root and finding.file."""
    mods: set[str] = set()
    rel = Path(finding_file)
    if rel.parts:
        first = rel.parts[0]
        mods.add(first[:-3] if first.endswith(".py") else first)
    if rel.suffix == ".py":
        mods.add(rel.stem)

    if repo_root.is_dir():
        for entry in repo_root.iterdir():
            if entry.is_file() and entry.suffix == ".py":
                mods.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                mods.add(entry.name)
    return mods - _BLOCKED_MODULES


def _is_test_authoring_error(output: str, test_filename: str) -> bool:
    """Detect test authoring/collection bugs rather than real product failures."""
    if any(marker in output for marker in ("ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError")):
        return True
    if _FIXTURE_NOT_FOUND_RE.search(output):
        return True
    return "NameError" in output and (test_filename in output or "test_repro_" in output)


def _read_target_content(repo_root: Path, finding_file: str) -> str:
    try:
        root_resolved = repo_root.resolve()
        candidate = (root_resolved / finding_file).resolve()
        if candidate.is_relative_to(root_resolved) and candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return ""


async def verify_with_red_test(
    finding: AdversarialFinding,
    repo_root: Path,
    judge_backend: ReviewBackend,
    *,
    skeptical_reason: str = "",
    content: str | None = None,
    timeout_secs: float = 15.0,
    python_exe: str | None = None,
) -> JudgeVerdict:
    """Ask the judge for a minimal failing pytest reproducer, sandbox its AST, and run it offline."""
    source_text = (
        content if content is not None else await asyncio.to_thread(_read_target_content, repo_root, finding.file)
    )
    snippet = _extract_snippet(source_text, finding.line_start, finding.line_end, context_lines=30)

    prompt = (
        "Write a minimal, deterministic pytest test that asserts the CORRECT expected behavior "
        "and therefore FAILS when the bug below is present.\n"
        f"Title: {finding.title}\n"
        f"File: {finding.file} (lines {finding.line_start}-{finding.line_end})\n"
        f"Repro hypothesis: {finding.repro_hypothesis}\n\n"
        f"Code snippet:\n{snippet}\n\n"
        "Respond strictly with JSON:\n"
        '{"test_code": "<valid pytest python code>"}'
    )
    try:
        raw = await judge_backend.generate_review(prompt)
    except Exception as exc:
        return JudgeVerdict(
            finding=finding,
            status="unverified",
            skeptical_reason=skeptical_reason or f"Red-test generation backend error: {exc}",
        )

    try:
        parsed = json.loads(_strip_think_and_fences(raw))
        test_code = parsed.get("test_code") if isinstance(parsed, dict) else None
    except Exception as exc:
        return JudgeVerdict(
            finding=finding,
            status="confirmed_static",
            skeptical_reason=skeptical_reason or f"Invalid red-test JSON from judge: {exc}",
        )

    if not isinstance(test_code, str) or not test_code.strip():
        return JudgeVerdict(
            finding=finding,
            status="confirmed_static",
            skeptical_reason=skeptical_reason or "Judge omitted test_code; kept as confirmed_static.",
        )

    extra_allowed = await asyncio.to_thread(_discover_repo_top_modules, repo_root, finding.file)
    ast_ok, ast_reasons = validate_repro_test_ast(test_code, extra_allowed_modules=extra_allowed)
    if not ast_ok:
        return JudgeVerdict(
            finding=finding,
            status="confirmed_static",
            skeptical_reason=f"AST sandbox rejected reproducer: {'; '.join(ast_reasons)}",
            repro_test_code=test_code,
        )

    safe_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", finding.id).strip("_") or "case"
    py_exec = python_exe or sys.executable

    with tempfile.TemporaryDirectory(prefix="orion_red_test_") as tmp_str:
        tmp_dir = Path(tmp_str)
        test_file = tmp_dir / f"test_repro_{safe_slug}.py"
        await asyncio.to_thread(test_file.write_text, test_code, encoding="utf-8")

        pytest_args = [py_exec, "-m", "pytest", "--disable-socket"]
        if sys.platform == "win32":
            # Repros run outside tests/ so tests/conftest.py is not loaded; ProactorEventLoop needs loopback self-pipe.
            pytest_args.append("--allow-hosts=127.0.0.1")
        pytest_args.extend(
            [
                "-o",
                "asyncio_mode=auto",
                "-p",
                "no:cacheprovider",
                "--rootdir",
                str(repo_root),
                "--basetemp",
                str(tmp_dir / "basetemp"),
                "--tb=short",
                "-q",
                str(test_file),
            ]
        )

        env = scrub_env(
            extra_env={
                "PYTHONPATH": str(repo_root),
                "PYTHONIOENCODING": "utf-8",
                "HYPOTHESIS_PROFILE": "ci",
            }
        )
        proc = await asyncio.create_subprocess_exec(
            *pytest_args,
            cwd=str(tmp_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_secs)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return JudgeVerdict(
                finding=finding,
                status="confirmed_static",
                skeptical_reason=skeptical_reason or f"Red test timed out after {timeout_secs}s",
                repro_test_code=test_code,
                pytest_output="TimeoutError",
            )

        output = (
            stdout_b.decode("utf-8", errors="replace") + "\n" + stderr_b.decode("utf-8", errors="replace")
        ).strip()
        if proc.returncode == 0:
            return JudgeVerdict(
                finding=finding,
                status="unproven",
                skeptical_reason=skeptical_reason or "Repro test passed; bug hypothesis was not reproduced.",
                repro_test_code=test_code,
                pytest_output=output,
            )

        if proc.returncode in (1, 2):
            if _is_test_authoring_error(output, test_file.name):
                return JudgeVerdict(
                    finding=finding,
                    status="confirmed_static",
                    skeptical_reason="Repro test failed with a test-authoring/collection error; downgraded to confirmed_static.",
                    repro_test_code=test_code,
                    pytest_output=output,
                )
            return JudgeVerdict(
                finding=finding,
                status="proven",
                skeptical_reason=skeptical_reason or "Bug reproduced via isolated failing pytest case.",
                repro_test_code=test_code,
                pytest_output=output,
            )

        return JudgeVerdict(
            finding=finding,
            status="confirmed_static",
            skeptical_reason=f"Pytest exited with code {proc.returncode}; downgraded to confirmed_static.",
            repro_test_code=test_code,
            pytest_output=output,
        )


async def run_adversarial_pipeline(
    repo_root: Path,
    *,
    diff_text: str = "",
    objective: str = "",
    file_contents: Mapping[str, str],
    critic_backend: ReviewBackend,
    judge_backend: ReviewBackend,
    strict_static: bool = False,
    timeout_secs: float = 15.0,
) -> tuple[list[JudgeVerdict], list[str]]:
    """Run adversarial critics, clean-room skeptical judge, red-test gate, and blocking evaluation."""
    norm_contents = {Path(k).as_posix(): v for k, v in file_contents.items()}
    findings = await run_adversarial_critics(
        norm_contents,
        critic_backend,
        diff_text=diff_text,
        objective=objective,
    )

    semaphore = asyncio.Semaphore(4)

    async def _evaluate_one(finding: AdversarialFinding) -> JudgeVerdict:
        async with semaphore:
            content = norm_contents.get(finding.file, "")
            status, reason = await run_skeptical_judge(finding, content, judge_backend)
            if status == "refuted":
                return JudgeVerdict(finding=finding, status="refuted", skeptical_reason=reason)
            if status == "unverified":
                return JudgeVerdict(finding=finding, status="unverified", skeptical_reason=reason)
            return await verify_with_red_test(
                finding,
                repo_root,
                judge_backend,
                skeptical_reason=reason,
                content=content,
                timeout_secs=timeout_secs,
            )

    verdicts = list(await asyncio.gather(*[_evaluate_one(f) for f in findings]))
    blocking_reasons: list[str] = []
    for verdict in verdicts:
        sev = verdict.finding.severity
        if sev not in _BLOCKING_SEVERITIES:
            continue
        if verdict.status == "proven" or (strict_static and verdict.status == "confirmed_static"):
            blocking_reasons.append(
                f"[{verdict.finding.id}] {verdict.status} ({sev}) "
                f"{verdict.finding.file}:{verdict.finding.line_start} - {verdict.finding.title}"
            )

    return verdicts, blocking_reasons
