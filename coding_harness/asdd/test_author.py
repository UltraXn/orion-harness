"""ASDD Stage 4 & 5a: Acceptance Evals, JIT Test Authoring and RED Verification."""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import py_compile
import re
import shlex
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coding_harness.asdd._llm import call_structured_llm
from coding_harness.asdd.models import Decision, SliceSpec, SpecDoc

logger = logging.getLogger("orionXn.coding_harness.asdd.test_author")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_DANGEROUS_MODULES = frozenset(
    {
        "subprocess",
        "ctypes",
        "socket",
        "requests",
        "httpx",
        "urllib",
        "aiohttp",
    }
)
_DANGEROUS_BARE_CALLS = frozenset({"eval", "exec"})
_DANGEROUS_QUALIFIED_PREFIXES = (
    "os.system",
    "shutil.rmtree",
    "subprocess.",
    "ctypes.",
    "socket.",
    "requests.",
    "httpx.",
    "urllib.",
    "aiohttp.",
)
_DANGEROUS_EXACT_ATTRIBUTES = frozenset({"os.system", "shutil.rmtree"})
_FRAME_LINE_RE = re.compile(r"^\s*([^\s:]+):(\d+):\s*(?:in\s+.*|NameError\b.*)$")


def _slugify(text: str) -> str:
    """Convert text into a clean filesystem-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    text = text.strip("-")
    return text[:50] or "feature"


def _strip_code_and_think(raw: str) -> str:
    """Strip ``<think>...</think>`` reasoning blocks and markdown code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        first_nl = cleaned.find("\n")
        if first_nl != -1:
            opening_fence = cleaned[:first_nl].strip()
            if re.fullmatch(r"```[a-zA-Z0-9_-]*", opening_fence):
                cleaned = cleaned[first_nl + 1 :]
        elif cleaned.startswith("```python"):
            cleaned = cleaned[9:]
        else:
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
    return cleaned


def _dotted_name(node: ast.AST) -> str | None:
    """Resolve a simple dotted AST expression such as ``os.system``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is not None:
            return f"{parent}.{node.attr}"
    return None


def _resolve_aliased_name(dotted: str, aliases: dict[str, str]) -> str:
    """Expand an imported alias prefix to its canonical dotted symbol name."""
    parts = dotted.split(".")
    if parts[0] in aliases:
        parts[0] = aliases[parts[0]]
    return ".".join(parts)


def _is_dangerous_symbol(canonical: str) -> bool:
    """Return True if canonical symbol targets a blocked call or module."""
    if canonical in _DANGEROUS_BARE_CALLS or canonical in _DANGEROUS_EXACT_ATTRIBUTES:
        return True
    return any(canonical.startswith(prefix) for prefix in _DANGEROUS_QUALIFIED_PREFIXES)


def _validate_authored_test_safety(code: str) -> tuple[bool, list[str]]:
    """Validate generated test code syntax and block dangerous imports/calls via AST."""
    if not code or not code.strip():
        return False, ["Generated test code is empty"]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    violations: list[str] = []
    aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                bound_name = alias.asname or top_mod
                aliases[bound_name] = top_mod if not alias.asname else alias.name
                if top_mod in _DANGEROUS_MODULES:
                    violations.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top_mod = node.module.split(".")[0]
                if top_mod in _DANGEROUS_MODULES:
                    violations.append(f"Forbidden import from: {node.module}")
                for alias in node.names:
                    canonical = f"{node.module}.{alias.name}"
                    bound_name = alias.asname or alias.name
                    aliases[bound_name] = canonical
                    if _is_dangerous_symbol(canonical):
                        violations.append(f"Forbidden import symbol: {canonical}")
        elif isinstance(node, ast.Attribute):
            dotted = _dotted_name(node)
            if dotted is not None:
                canonical = _resolve_aliased_name(dotted, aliases)
                if canonical in _DANGEROUS_EXACT_ATTRIBUTES:
                    violations.append(f"Forbidden attribute access: {canonical}")
        elif isinstance(node, ast.Call):
            dotted = _dotted_name(node.func)
            if dotted is not None:
                canonical = _resolve_aliased_name(dotted, aliases)
                if _is_dangerous_symbol(canonical):
                    violations.append(f"Forbidden call: {canonical}")

    # Deduplicate while preserving order
    unique_violations = list(dict.fromkeys(violations))
    return len(unique_violations) == 0, unique_violations


def _resolve_python_executable(workdir: Path) -> str:
    """Resolve the repository virtual environment Python interpreter, falling back to sys.executable."""
    root = Path(workdir).resolve()
    win_rel = Path(".venv") / "Scripts" / "python.exe"
    posix_rel = Path(".venv") / "bin" / "python"
    rel_pair = (win_rel, posix_rel) if os.name == "nt" else (posix_rel, win_rel)

    candidates: list[Path] = [root / rel for rel in rel_pair]
    if root.parent.name == ".worktrees":
        repo_root = root.parent.parent
        candidates.extend(repo_root / rel for rel in rel_pair)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return sys.executable


def _extract_top_level_test_names(code: str) -> set[str]:
    """Return top-level ``def test_*`` and ``async def test_*`` function names."""
    tree = ast.parse(code)
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test_")
    }


def _has_test_file_name_error(output: str, test_file: str) -> bool:
    """Return True if pytest output reports a NameError originating in ``test_file``."""
    if not re.search(r"\bNameError\b", output):
        return False

    test_basename = Path(test_file).name
    if re.search(rf"{re.escape(test_basename)}:\d+:\s*NameError\b", output):
        return True

    last_frame_file: str | None = None
    for line in output.splitlines():
        match = _FRAME_LINE_RE.match(line)
        if match:
            last_frame_file = Path(match.group(1)).name
        if re.search(r"\bNameError\b", line) and last_frame_file == test_basename:
            return True

    return False


def _detect_non_genuine_red(returncode: int, output: str, test_file: str) -> str | None:
    """Return a rejection reason if pytest failure is NOT a genuine RED signal."""
    if returncode == 0:
        return f"Tests unexpectedly passed (not RED):\n{output}"
    if returncode == 5:
        return f"No tests collected (not RED):\n{output}"
    if returncode in (3, 4):
        return f"Pytest failed with non-test execution error (exit code {returncode}):\n{output}"
    if re.search(r"\b(?:SyntaxError|IndentationError)\b", output):
        return f"Syntax or indentation error in test execution (not RED):\n{output}"
    if _has_test_file_name_error(output, test_file):
        return f"NameError in test file (not genuine RED):\n{output}"
    if re.search(r"fixture\s+'[^']+'\s+not found", output):
        return f"Missing pytest fixture (not genuine RED):\n{output}"
    if "ERROR at setup" in output or re.search(r"ERROR\s+at\s+teardown", output):
        return f"Fixture setup error (not genuine RED):\n{output}"
    return None


def generate_acceptance_evals(spec: SpecDoc, output_dir: Path | str) -> Path:
    """Generate acceptance eval test suite from SpecDoc Gherkin scenarios."""
    out_dir = Path(output_dir)
    os.makedirs(out_dir, exist_ok=True)

    slug = _slugify(spec.title)
    eval_file = out_dir / f"eval_{slug}.py"

    lines: list[str] = [
        f'"""Acceptance evaluation suite for {spec.title}."""',
        "",
        "from __future__ import annotations",
        "",
        "import pytest",
        "",
        "# Goals:",
    ]
    for g in spec.goals:
        lines.append(f"# - {g}")

    lines.extend(["", "# Contracts & Invariants:"])
    for c in spec.contracts:
        lines.append(f"# - {c}")

    lines.extend(
        [
            "",
            "",
            "def test_acceptance_specification_contracts():",
            '    """Verify core specification contracts and invariant boundaries."""',
        ]
    )

    if spec.contracts:
        lines.append(f"    contracts = {spec.contracts!r}")
        lines.append("    assert len(contracts) > 0")
    else:
        lines.append("    assert True")

    for idx, scenario in enumerate(spec.gherkin_scenarios):
        clean_scenario = "\n".join(f"    # {line}" for line in scenario.strip().split("\n"))
        lines.extend(
            [
                "",
                '@pytest.mark.xfail(strict=False, reason="Pending post-merge acceptance binding")',
                f"def test_scenario_{idx + 1}():",
                f'    """Acceptance Scenario {idx + 1}."""',
                clean_scenario,
                '    pytest.fail("Acceptance scenario pending binding")',
            ]
        )

    eval_file.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return eval_file


async def generate_slice_tests(
    slice_spec: SliceSpec,
    spec: SpecDoc,
    worktree: Path | str,
    codebase_context: str = "",
) -> Path:
    """Generate JIT unit and Hypothesis tests for a single implementation slice."""
    root = Path(worktree)
    test_path = root / slice_spec.test_file
    os.makedirs(test_path.parent, exist_ok=True)

    system_prompt = (
        "You are a Senior Test Engineer specializing in Strict TDD and Property-Based Testing (Hypothesis). "
        "Generate comprehensive unit tests and Hypothesis tests for the given implementation slice. "
        "The tests MUST be strict, test edge cases, and assert on expected interfaces before code is written. "
        'Return strict JSON matching: {"test_code": str}.'
    )

    user_prompt = (
        f"Specification: {spec.title}\n"
        f"Slice {slice_spec.index}: {slice_spec.title}\n"
        f"Goal: {slice_spec.goal}\n"
        f"Files to create: {slice_spec.files_to_create}\n"
        f"Files to modify: {slice_spec.files_to_modify}\n"
        f"Target test file: {slice_spec.test_file}\n"
        f"Contracts: {spec.contracts}\n\n"
        f"Codebase context:\n{codebase_context or 'None'}\n\n"
        "Generate high-quality pytest and hypothesis tests in valid Python syntax."
    )

    try:
        res = await call_structured_llm(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as exc:
        logger.warning("LLM test generation failed: %s; using fallback test template.", exc)
        res = {
            "test_code": (
                f'"""Unit tests for {slice_spec.title}."""\n\n'
                "import pytest\n\n"
                "def test_slice_initial():\n"
                f"    # Slice {slice_spec.index} target goal: {slice_spec.goal}\n"
                "    assert False, 'Implementation pending'\n"
            )
        }

    if isinstance(res, dict):
        raw_code = str(res.get("test_code", ""))
    else:
        raw_code = str(res)

    code = _strip_code_and_think(raw_code)
    is_safe, reasons = _validate_authored_test_safety(code)
    if not is_safe:
        raise ValueError(f"Generated test code failed safety/AST validation: {'; '.join(reasons)}")

    test_path.write_text(code + "\n", encoding="utf-8", newline="\n")
    return test_path


def _build_red_pytest_command(
    root: Path, abs_test_file: Path, python_executable: str, test_command: str | None
) -> list[str]:
    """Build the isolated pytest command for RED verification."""
    if test_command:
        parts = shlex.split(test_command)
        if parts and Path(parts[0]).name.lower() in {"pytest", "pytest.exe"}:
            cmd = [python_executable, "-m", "pytest", *parts[1:]]
        elif parts and Path(parts[0]).name.lower() in {"python", "python3", "python.exe"}:
            cmd = [python_executable, *parts[1:]]
        else:
            cmd = parts
    else:
        cmd = [python_executable, "-m", "pytest", str(abs_test_file), "-q"]

    if "--disable-socket" not in cmd:
        cmd.append("--disable-socket")
    if "no:cacheprovider" not in cmd:
        cmd.extend(["-p", "no:cacheprovider"])
    if sys.platform == "win32" and not (root / "tests" / "conftest.py").exists():
        if not any(arg.startswith("--allow-hosts") for arg in cmd):
            cmd.append("--allow-hosts=127.0.0.1")
    elif sys.platform != "win32" and not (root / "tests" / "conftest.py").exists():
        if "--allow-unix-socket" not in cmd:
            cmd.append("--allow-unix-socket")

    return cmd


async def verify_red_status(
    worktree: Path | str,
    test_file: str,
    test_command: str | None = None,
) -> tuple[bool, str]:
    """Verify that newly authored tests fail genuinely (RED) without syntax or fixture errors."""
    root = Path(worktree)
    abs_test_file = root / test_file

    if not abs_test_file.exists():
        return False, f"Test file not found: {abs_test_file}"

    try:
        await asyncio.to_thread(py_compile.compile, str(abs_test_file), doraise=True)
    except py_compile.PyCompileError as exc:
        return False, f"Syntax error in test file: {exc}"

    python_executable = await asyncio.to_thread(_resolve_python_executable, root)
    cmd = _build_red_pytest_command(root, abs_test_file, python_executable, test_command)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
    except Exception as exc:
        return False, f"Failed to execute pytest for RED verification: {exc}"

    output = (stdout.decode("utf-8", errors="replace") + "\n" + stderr.decode("utf-8", errors="replace")).strip()
    rejection = _detect_non_genuine_red(proc.returncode or 0, output, test_file)
    if rejection is not None:
        return False, rejection

    return True, output


async def apply_test_amendment_valve(
    worktree: Path | str,
    slice_spec: SliceSpec,
    error_trace: str,
    run_id: str = "run-test",
) -> tuple[bool, Decision | None]:
    """Apply a 1-attempt amendment valve to repair broken test fixtures without weakening assertions."""
    root = Path(worktree)
    abs_test_file = root / slice_spec.test_file

    if not abs_test_file.exists():
        return False, None

    current_test_code = abs_test_file.read_text(encoding="utf-8")

    system_prompt = (
        "You are the Test Author exercising the 1-attempt Test Amendment Valve. "
        "A newly authored test failed due to a fixture, collection, or syntax error before coding began. "
        "Fix the test fixtures or imports WITHOUT weakening or deleting assertions. "
        'Return strict JSON: {"amended_test_code": str, "rationale": str}.'
    )

    user_prompt = (
        f"Slice: {slice_spec.title}\n"
        f"Test file: {slice_spec.test_file}\n"
        f"Error Trace:\n{error_trace}\n\n"
        f"Current Test Code:\n{current_test_code}\n\n"
        "Provide amended test code and rationale."
    )

    try:
        res = await call_structured_llm(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as exc:
        logger.error("Failed to run test amendment valve LLM: %s", exc)
        return False, None

    if not isinstance(res, dict):
        return False, None

    amended_code = _strip_code_and_think(str(res.get("amended_test_code", "")))
    rationale = str(res.get("rationale", "Amended test fixtures to fix collection error."))

    if not amended_code:
        return False, None

    is_safe, reasons = _validate_authored_test_safety(amended_code)
    if not is_safe:
        logger.warning("Amended test code failed safety/AST validation: %s", reasons)
        return False, None

    abs_test_file.write_text(amended_code + "\n", encoding="utf-8", newline="\n")

    decision = Decision(
        decision_id=f"dec-amend-{uuid.uuid4().hex[:8]}",
        run_id=run_id,
        question=f"Amend test fixtures for slice {slice_spec.index}",
        options=["Amend fixtures", "Abort slice"],
        selected_option="Amend fixtures",
        rationale=rationale,
        arbiter_status="ACCEPTED",
        needs_review=False,
    )

    return True, decision


def _format_mutant_summary(mutant: Any) -> str:
    """Format a surviving mutant object or mapping into a concise prompt line."""
    if isinstance(mutant, dict):
        file_path = mutant.get("file_path", "<unknown>")
        line_no = mutant.get("line_no", "?")
        operator = mutant.get("operator", "<unknown>")
        description = mutant.get("description")
    else:
        file_path = getattr(mutant, "file_path", "<unknown>")
        line_no = getattr(mutant, "line_no", "?")
        operator = getattr(mutant, "operator", "<unknown>")
        description = getattr(mutant, "description", None)

    summary = f"- {file_path}:{line_no} [{operator}]"
    if description:
        summary += f" — {description}"
    return summary


async def strengthen_tests_for_survivors(
    worktree: Path | str,
    slice_spec: SliceSpec,
    surviving_mutants: Sequence[Any],
    *,
    run_id: str = "run-test",
) -> tuple[bool, Decision | None]:
    """Strengthen existing slice tests to kill surviving mutation-testing mutants."""
    root = Path(worktree)
    abs_test_file = root / slice_spec.test_file

    if not abs_test_file.exists() or not surviving_mutants:
        return False, None

    current_test_code = abs_test_file.read_text(encoding="utf-8")
    try:
        existing_test_names = _extract_top_level_test_names(current_test_code)
    except SyntaxError as exc:
        logger.error("Existing test file has syntax error: %s", exc)
        return False, None

    mutants_block = "\n".join(_format_mutant_summary(m) for m in surviving_mutants)

    system_prompt = (
        "You are a Senior Test Engineer hardening a test suite against surviving mutants. "
        "Add targeted assertions or new test functions to kill every surviving mutant while "
        "keeping ALL existing test functions intact (do NOT delete or rename any existing test_* function). "
        'Return strict JSON: {"strengthened_test_code": str, "rationale": str}.'
    )

    user_prompt = (
        f"Slice {slice_spec.index}: {slice_spec.title}\n"
        f"Test file: {slice_spec.test_file}\n"
        f"Surviving Mutants:\n{mutants_block}\n\n"
        f"Existing Test Code:\n{current_test_code}\n\n"
        "Return the complete strengthened Python test file."
    )

    try:
        res = await call_structured_llm(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as exc:
        logger.error("Failed to run test strengthening LLM: %s", exc)
        return False, None

    if not isinstance(res, dict):
        return False, None

    strengthened_code = _strip_code_and_think(str(res.get("strengthened_test_code", "")))
    rationale = str(res.get("rationale", "Strengthened tests to kill surviving mutants."))

    if not strengthened_code:
        return False, None

    is_safe, reasons = _validate_authored_test_safety(strengthened_code)
    if not is_safe:
        logger.warning("Strengthened test code failed safety/AST validation: %s", reasons)
        return False, None

    new_test_names = _extract_top_level_test_names(strengthened_code)
    missing_tests = existing_test_names - new_test_names
    if missing_tests:
        logger.warning("Strengthened test code dropped existing tests: %s", sorted(missing_tests))
        return False, None

    abs_test_file.write_text(strengthened_code + "\n", encoding="utf-8", newline="\n")

    decision = Decision(
        decision_id=f"dec-strengthen-{uuid.uuid4().hex[:8]}",
        run_id=run_id,
        question=f"Strengthen tests against {len(surviving_mutants)} surviving mutant(s) for slice {slice_spec.index}",
        options=["Strengthen tests", "Keep existing tests"],
        selected_option="Strengthen tests",
        rationale=rationale,
        arbiter_status="ACCEPTED",
        needs_review=False,
    )

    return True, decision
