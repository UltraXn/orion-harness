"""Windows-native zero-copy diff-scoped AST mutation testing engine."""

from __future__ import annotations

import ast
import asyncio
import copy
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from coding_harness.review.diff import parse_diff
from coding_harness.testing.contracts import (
    DiffMutationReport,
    MutantResult,
    MutantSpec,
    compute_mutation_report,
)

_OPERATOR_PRIORITY: dict[str, int] = {
    "GtE->Gt": 0,
    "Gt->GtE": 0,
    "LtE->Lt": 0,
    "Lt->LtE": 0,
    "Eq->NotEq": 0,
    "NotEq->Eq": 0,
    "And->Or": 0,
    "Or->And": 0,
    "NotRemove": 0,
    "Add->Sub": 1,
    "Sub->Add": 1,
    "ReturnNone": 1,
    "TrueFalse": 1,
    "NumInc": 2,
    "NumDec": 2,
}

_COMPARE_MAP: dict[type[ast.cmpop], tuple[str, type[ast.cmpop]]] = {
    ast.GtE: ("GtE->Gt", ast.Gt),
    ast.Gt: ("Gt->GtE", ast.GtE),
    ast.LtE: ("LtE->Lt", ast.Lt),
    ast.Lt: ("Lt->LtE", ast.LtE),
    ast.Eq: ("Eq->NotEq", ast.NotEq),
    ast.NotEq: ("NotEq->Eq", ast.Eq),
}

_LOGGER_NAMES = frozenset({"logger", "log", "logging", "_logger", "_log"})

_SITECUSTOMIZE_SOURCE = """import importlib.abc
import importlib.util
import os
import sys


class _OrionMutantFinder(importlib.abc.MetaPathFinder):
    def __init__(self, target_module: str, mutant_file: str, pkg_dir: str) -> None:
        self._target_module = target_module
        self._mutant_file = mutant_file
        self._pkg_dir = pkg_dir

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != self._target_module:
            return None
        locs = [self._pkg_dir] if self._pkg_dir else None
        return importlib.util.spec_from_file_location(
            fullname,
            self._mutant_file,
            submodule_search_locations=locs,
        )


_mod = os.environ.get("ORION_MUTANT_MODULE", "")
_file = os.environ.get("ORION_MUTANT_FILE", "")
_pkg = os.environ.get("ORION_MUTANT_PKG_DIR", "")
if _mod and _file:
    sys.meta_path.insert(0, _OrionMutantFinder(_mod, _file, _pkg))
"""


@dataclass(frozen=True)
class _SiteInfo:
    site_id: int
    line_no: int
    operator: str
    description: str


def _normalize_rel_path(path: str) -> str:
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _is_test_or_excluded_py(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    if not norm.endswith(".py"):
        return True
    parts = Path(norm).parts
    if not parts:
        return True
    if parts[0] in {".venv", ".git", ".worktrees"}:
        return True
    if "tests" in parts[:-1]:
        return True
    name = parts[-1]
    return name == "conftest.py" or name.endswith("_test.py") or (len(parts) == 1 and name.startswith("test_"))


def path_to_module_name(rel_path: str) -> str:
    """Convert a repository-relative Python path into an importable dotted module name."""
    norm = _normalize_rel_path(rel_path)
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def extract_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse a unified git diff into changed/added line numbers per non-test Python file."""
    changed: dict[str, set[int]] = {}
    for file_diff in parse_diff(diff_text):
        if file_diff.status == "deleted" or file_diff.is_binary or not file_diff.new_path:
            continue
        rel = _normalize_rel_path(file_diff.new_path)
        if _is_test_or_excluded_py(rel):
            continue
        lines: set[int] = set()
        for hunk in file_diff.hunks:
            lines.update(ln for ln in hunk.added_lines() if ln is not None)
        if lines:
            changed.setdefault(rel, set()).update(lines)
    return changed


def parse_line_ranges(specs: Sequence[str]) -> dict[str, set[int]]:
    """Parse CLI line specs such as 'compactor/engine.py:10-12' or 'tools.py:42'."""
    parsed: dict[str, set[int]] = {}
    for raw in specs:
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid line range spec {raw!r}; expected 'path:line' or 'path:start-end'")
        path_part, range_part = item.rsplit(":", 1)
        rel = _normalize_rel_path(path_part)
        if not rel:
            raise ValueError(f"Empty path in line range spec {raw!r}")
        target_lines = parsed.setdefault(rel, set())
        for chunk in range_part.split(","):
            token = chunk.strip()
            if not token:
                continue
            if "-" in token:
                start_s, end_s = token.split("-", 1)
                start, end = int(start_s), int(end_s)
                if start < 1 or end < start:
                    raise ValueError(f"Invalid line range {token!r} in {raw!r}")
                target_lines.update(range(start, end + 1))
            else:
                line_no = int(token)
                if line_no < 1:
                    raise ValueError(f"Line number must be >= 1 in {raw!r}")
                target_lines.add(line_no)
    return parsed


def _is_logger_call(node: ast.Call) -> bool:
    func = node.func
    if not isinstance(func, ast.Attribute):
        return False
    target = func.value
    if isinstance(target, ast.Name) and target.id in _LOGGER_NAMES:
        return True
    return isinstance(target, ast.Attribute) and target.attr in _LOGGER_NAMES


def _is_main_guard(test: ast.expr) -> bool:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left, right = test.left, test.comparators[0]
    pair = (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )
    return pair


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _has_docstring(body: Sequence[ast.stmt]) -> bool:
    return (
        bool(body)
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )


class _AstSiteEngine:
    """Single-definition AST walker that both enumerates mutation sites and applies one site."""

    def __init__(self, target_site_id: int | None = None) -> None:
        self.target_site_id = target_site_id
        self.sites: list[_SiteInfo] = []
        self._counter = 0
        self._applied = False

    def run(self, node: ast.AST) -> ast.AST:
        return self._visit(node)

    def _emit(self, line_no: int, operator: str, description: str) -> bool:
        site_id = self._counter
        self._counter += 1
        if self.target_site_id is None:
            self.sites.append(_SiteInfo(site_id=site_id, line_no=line_no, operator=operator, description=description))
            return False
        if site_id == self.target_site_id:
            self._applied = True
            return True
        return False

    def _visit_body(self, stmts: list[ast.stmt], *, skip_docstring: bool = False) -> list[ast.stmt]:
        start = 1 if skip_docstring and _has_docstring(stmts) else 0
        for idx in range(start, len(stmts)):
            if self._applied:
                break
            stmts[idx] = self._visit(stmts[idx])  # type: ignore[assignment]
        return stmts

    def _visit(self, node: ast.AST) -> ast.AST:
        if self._applied:
            return node

        if isinstance(node, ast.Import | ast.ImportFrom | ast.Global | ast.Nonlocal):
            return node

        if isinstance(node, ast.Module):
            self._visit_body(node.body, skip_docstring=True)
            return node

        if isinstance(node, ast.ClassDef):
            self._visit_body(node.body, skip_docstring=True)
            return node

        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for default in node.args.defaults:
                self._visit(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    self._visit(default)
            self._visit_body(node.body, skip_docstring=True)
            return node

        if isinstance(node, ast.AnnAssign):
            node.target = self._visit(node.target)  # type: ignore[assignment]
            if node.value is not None:
                node.value = self._visit(node.value)  # type: ignore[assignment]
            return node

        if isinstance(node, ast.Dict):
            for idx, val in enumerate(node.values):
                if self._applied:
                    break
                node.values[idx] = self._visit(val)  # type: ignore[assignment]
            return node

        if isinstance(node, ast.Call) and _is_logger_call(node):
            return node

        if isinstance(node, ast.If) and (_is_main_guard(node.test) or _is_type_checking_guard(node.test)):
            self._visit_body(node.orelse, skip_docstring=False)
            return node

        if isinstance(node, ast.Compare):
            for idx, op in enumerate(node.ops):
                spec = _COMPARE_MAP.get(type(op))
                if spec is not None:
                    op_name, replacement_cls = spec
                    if self._emit(node.lineno, op_name, f"Replace {type(op).__name__} with {replacement_cls.__name__}"):
                        node.ops[idx] = replacement_cls()
                        return node
            return self._visit_children(node)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                if self._emit(node.lineno, "And->Or", "Replace 'and' with 'or'"):
                    node.op = ast.Or()
                    return node
            elif isinstance(node.op, ast.Or):
                if self._emit(node.lineno, "Or->And", "Replace 'or' with 'and'"):
                    node.op = ast.And()
                    return node
            return self._visit_children(node)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            if self._emit(node.lineno, "NotRemove", "Remove unary 'not'"):
                return node.operand
            node.operand = self._visit(node.operand)  # type: ignore[assignment]
            return node

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                if self._emit(node.lineno, "Add->Sub", "Replace '+' with '-'"):
                    node.op = ast.Sub()
                    return node
            elif isinstance(node.op, ast.Sub):
                if self._emit(node.lineno, "Sub->Add", "Replace '-' with '+'"):
                    node.op = ast.Add()
                    return node
            return self._visit_children(node)

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                if self._emit(node.lineno, "TrueFalse", f"Flip {val!r} to {not val!r}"):
                    node.value = not val
                    return node
            elif isinstance(val, int | float) and math.isfinite(val):
                if self._emit(node.lineno, "NumInc", f"Increment {val!r} to {val + 1!r}"):
                    node.value = val + 1
                    return node
                if self._emit(node.lineno, "NumDec", f"Decrement {val!r} to {val - 1!r}"):
                    node.value = val - 1
                    return node
            return node

        if isinstance(node, ast.Return):
            if node.value is not None and not (isinstance(node.value, ast.Constant) and node.value.value is None):
                if self._emit(node.lineno, "ReturnNone", "Replace return expression with None"):
                    node.value = ast.Constant(value=None)
                    return node
            return self._visit_children(node)

        return self._visit_children(node)

    def _visit_children(self, node: ast.AST) -> ast.AST:
        for field, old_value in ast.iter_fields(node):
            if self._applied:
                break
            if isinstance(old_value, list):
                new_list = []
                for item in old_value:
                    if isinstance(item, ast.AST) and not self._applied:
                        new_list.append(self._visit(item))
                    else:
                        new_list.append(item)
                setattr(node, field, new_list)
            elif isinstance(old_value, ast.AST):
                setattr(node, field, self._visit(old_value))
        return node


def generate_mutants_for_file(
    source_text: str,
    rel_path: str,
    *,
    target_lines: set[int] | None = None,
) -> list[MutantSpec]:
    """Generate diff-scoped AST MutantSpecs for a Python source file."""
    norm_path = _normalize_rel_path(rel_path)
    module_name = path_to_module_name(norm_path)
    tree = ast.parse(source_text)

    scanner = _AstSiteEngine(target_site_id=None)
    scanner.run(tree)

    mutants: list[MutantSpec] = []
    for site in scanner.sites:
        if target_lines is not None and site.line_no not in target_lines:
            continue
        mutated_tree = copy.deepcopy(tree)
        _AstSiteEngine(target_site_id=site.site_id).run(mutated_tree)
        mutated_code = ast.unparse(mutated_tree)
        mutants.append(
            MutantSpec(
                mutant_id=f"{norm_path}:{site.line_no}:{site.site_id}:{site.operator}",
                module_name=module_name,
                file_path=norm_path,
                line_no=site.line_no,
                operator=site.operator,
                description=site.description,
                mutated_code=mutated_code,
            )
        )
    return mutants


def select_stratified_mutants(mutants_by_file: dict[str, list[MutantSpec]], max_mutants: int) -> list[MutantSpec]:
    """Select up to max_mutants across files using priority-sorted round-robin sampling."""
    if max_mutants <= 0:
        return []
    queues: list[list[MutantSpec]] = []
    for specs in mutants_by_file.values():
        if not specs:
            continue
        ordered = sorted(specs, key=lambda m: (_OPERATOR_PRIORITY.get(m.operator, 99), m.line_no, m.mutant_id))
        queues.append(ordered)

    selected: list[MutantSpec] = []
    idx = 0
    while len(selected) < max_mutants and queues:
        next_queues: list[list[MutantSpec]] = []
        for q in queues:
            if len(selected) >= max_mutants:
                break
            if idx < len(q):
                selected.append(q[idx])
            if idx + 1 < len(q):
                next_queues.append(q)
        queues = next_queues if len(selected) < max_mutants else []
        idx += 1
    return selected


def _read_test_corpus(directory: Path, pattern: str, repo_root: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    if directory.is_dir():
        for test_file in sorted(directory.glob(pattern)):
            rel_path = _normalize_rel_path(str(test_file.relative_to(repo_root)))
            texts[rel_path] = test_file.read_text(encoding="utf-8", errors="replace")
    return texts


def discover_bot_tests_by_file(repo_root: Path, target_files: Sequence[str]) -> dict[str, list[str]]:
    """Map each target Python file to its matching unit and Hypothesis property test files."""
    root = Path(repo_root)
    prop_texts = _read_test_corpus(root / "tests" / "properties", "test_prop_*.py", root)
    unit_texts = _read_test_corpus(root / "tests", "test_*.py", root)

    mapping: dict[str, list[str]] = {}
    for target in target_files:
        norm_target = _normalize_rel_path(target)
        p = Path(norm_target)
        stem = p.stem
        parts = p.with_suffix("").parts
        clean_parts = parts[:-1] if parts and parts[-1] == "__init__" else parts
        dotted = ".".join(clean_parts)
        parent_pkg = ".".join(clean_parts[:-1])

        candidates: list[str] = []
        if stem and stem != "__init__":
            candidates.append(f"tests/test_{stem}.py")
        if len(parts) >= 2:
            pkg = parts[0]
            candidates.append(f"tests/test_{pkg}.py")
            if stem and stem != "__init__":
                candidates.append(f"tests/test_{pkg}_{stem}.py")
                candidates.append(f"tests/test_{'_'.join(clean_parts)}.py")

        exact_matched: set[str] = {cand for cand in candidates if (root / cand).is_file()}

        specific_patterns: list[re.Pattern[str]] = []
        if dotted:
            specific_patterns.append(re.compile(rf"\b{re.escape(dotted)}\b"))
        if stem and stem != "__init__":
            specific_patterns.append(re.compile(rf"\b{re.escape(stem)}\b"))

        import_patterns: list[re.Pattern[str]] = []
        if dotted:
            import_patterns.append(re.compile(rf"\b(?:from|import)\s+{re.escape(dotted)}\b"))
        if parent_pkg and stem and stem != "__init__":
            import_patterns.append(
                re.compile(rf"\bfrom\s+{re.escape(parent_pkg)}\s+import\b[^\n]*\b{re.escape(stem)}\b")
            )
            import_patterns.append(
                re.compile(rf"\bfrom\s+{re.escape(parent_pkg)}\s+import\s*\([^)]*\b{re.escape(stem)}\b", re.DOTALL)
            )

        is_mutation_target = stem == "mutation"
        unit_import_matches = [
            rel_unit
            for rel_unit, text in unit_texts.items()
            if rel_unit not in exact_matched
            and (is_mutation_target or rel_unit != "tests/test_coding_harness_mutation.py")
            and any(pat.search(text) for pat in import_patterns)
        ]

        matched_props = {
            rel_prop for rel_prop, text in prop_texts.items() if any(pat.search(text) for pat in specific_patterns)
        }
        has_specific_unit_match = any(
            any(pat.search(unit_texts[rel_unit]) for pat in specific_patterns)
            for rel_unit in exact_matched
            if rel_unit in unit_texts
        )
        if not matched_props and not unit_import_matches and not has_specific_unit_match and len(parts) >= 2:
            top_pkg_pat = re.compile(rf"(?:from|import)\s+{re.escape(parts[0])}\b")
            matched_props = {rel_prop for rel_prop, text in prop_texts.items() if top_pkg_pat.search(text)}

        ordered_matches: list[str] = sorted(exact_matched)
        if not exact_matched and unit_import_matches:
            unit_import_matches.sort(
                key=lambda rel: (0 if (stem and stem != "__init__" and stem in Path(rel).stem) else 1, rel)
            )
            has_stem_match = bool(stem and stem != "__init__" and stem in Path(unit_import_matches[0]).stem)
            ordered_matches.extend(unit_import_matches[:1] if has_stem_match else unit_import_matches[:2])
        ordered_matches.extend(sorted(matched_props))

        mapping[norm_target] = list(dict.fromkeys(ordered_matches))
    return mapping


def _build_pytest_env(
    repo_root: Path, shadow_dir: Path | None = None, spec: MutantSpec | None = None
) -> dict[str, str]:
    env = os.environ.copy()
    env["HYPOTHESIS_PROFILE"] = "mutation"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    py_paths = [str(repo_root)]
    if shadow_dir is not None:
        py_paths.insert(0, str(shadow_dir))
    existing_pp = env.get("PYTHONPATH", "").strip()
    if existing_pp:
        py_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    if spec is not None and shadow_dir is not None:
        env["ORION_MUTANT_MODULE"] = spec.module_name
        env["ORION_MUTANT_FILE"] = str(shadow_dir / "mutant.py")
        if spec.file_path.endswith("__init__.py"):
            env["ORION_MUTANT_PKG_DIR"] = str((repo_root / Path(spec.file_path).parent).resolve())
        else:
            env.pop("ORION_MUTANT_PKG_DIR", None)
    else:
        env.pop("ORION_MUTANT_MODULE", None)
        env.pop("ORION_MUTANT_FILE", None)
        env.pop("ORION_MUTANT_PKG_DIR", None)
    return env


def _write_shadow_overlay(shadow_dir: Path, mutated_code: str) -> None:
    (shadow_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_SOURCE, encoding="utf-8")
    (shadow_dir / "mutant.py").write_text(mutated_code, encoding="utf-8")


def _tail_excerpt(stdout_bytes: bytes, stderr_bytes: bytes, max_chars: int = 400) -> str:
    combined = (
        stdout_bytes.decode("utf-8", errors="replace") + "\n" + stderr_bytes.decode("utf-8", errors="replace")
    ).strip()
    if len(combined) <= max_chars:
        return combined
    return combined[-max_chars:]


async def _run_pytest_subprocess(
    python_exe: str,
    repo_root: Path,
    test_files: Sequence[str],
    env: dict[str, str],
    timeout_s: float,
) -> tuple[int | None, str]:
    proc = await asyncio.create_subprocess_exec(
        python_exe,
        "-m",
        "pytest",
        "--assert=plain",
        "--disable-socket",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:cov",
        "-q",
        "-x",
        *test_files,
        cwd=str(repo_root),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return None, f"Timed out after {timeout_s:.1f}s"
    return proc.returncode, _tail_excerpt(stdout_b, stderr_b)


async def _run_single_mutant(
    spec: MutantSpec,
    file_tests: Sequence[str],
    repo_root: Path,
    python_exe: str,
    timeout_per_mutant: float,
    semaphore: asyncio.Semaphore,
) -> MutantResult:
    async with semaphore:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="orion_mut_", ignore_cleanup_errors=True) as tmp_dir:
            shadow_dir = Path(tmp_dir)
            _write_shadow_overlay(shadow_dir, spec.mutated_code)
            env = _build_pytest_env(repo_root, shadow_dir=shadow_dir, spec=spec)
            returncode, excerpt = await _run_pytest_subprocess(
                python_exe,
                repo_root,
                file_tests,
                env,
                timeout_per_mutant,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if returncode is None:
            return MutantResult(
                mutant_id=spec.mutant_id,
                file_path=spec.file_path,
                line_no=spec.line_no,
                operator=spec.operator,
                description=spec.description,
                status="timeout",
                duration_ms=elapsed_ms,
                error_excerpt=excerpt,
            )
        if returncode == 0:
            return MutantResult(
                mutant_id=spec.mutant_id,
                file_path=spec.file_path,
                line_no=spec.line_no,
                operator=spec.operator,
                description=spec.description,
                status="survived",
                duration_ms=elapsed_ms,
                error_excerpt=None,
            )
        if returncode == 5:
            return MutantResult(
                mutant_id=spec.mutant_id,
                file_path=spec.file_path,
                line_no=spec.line_no,
                operator=spec.operator,
                description=spec.description,
                status="survived",
                duration_ms=elapsed_ms,
                error_excerpt="No tests collected (pytest exit code 5)",
            )
        return MutantResult(
            mutant_id=spec.mutant_id,
            file_path=spec.file_path,
            line_no=spec.line_no,
            operator=spec.operator,
            description=spec.description,
            status="killed",
            duration_ms=elapsed_ms,
            error_excerpt=excerpt or f"pytest exited with code {returncode}",
        )


def _resolve_target_lines_by_file(
    repo_root: Path,
    *,
    diff_text: str,
    target_files: Sequence[str] | None,
    line_ranges: dict[str, set[int]] | None,
    full_file: bool,
) -> dict[str, set[int] | None]:
    changed_by_file = extract_changed_lines(diff_text) if diff_text else {}
    norm_ranges = {_normalize_rel_path(k): set(v) for k, v in (line_ranges or {}).items()}

    if target_files is not None:
        ordered_files = [_normalize_rel_path(f) for f in target_files]
    else:
        seen: set[str] = set()
        ordered_files = []
        for path in [*norm_ranges.keys(), *changed_by_file.keys()]:
            if path not in seen:
                seen.add(path)
                ordered_files.append(path)

    resolved: dict[str, set[int] | None] = {}
    for rel in ordered_files:
        if _is_test_or_excluded_py(rel) or not (repo_root / rel).is_file():
            continue
        if rel in norm_ranges:
            resolved[rel] = norm_ranges[rel]
        elif full_file:
            resolved[rel] = None
        elif rel in changed_by_file:
            resolved[rel] = changed_by_file[rel]
    return resolved


def _prepare_mutation_plan(
    repo_root: Path,
    *,
    diff_text: str,
    target_files: Sequence[str] | None,
    line_ranges: dict[str, set[int]] | None,
    full_file: bool,
    test_targets: Sequence[str] | None,
    max_mutants: int,
) -> tuple[Path, list[MutantSpec], dict[str, str], dict[str, list[str]]]:
    root = Path(repo_root).resolve()
    lines_by_file = _resolve_target_lines_by_file(
        root,
        diff_text=diff_text,
        target_files=target_files,
        line_ranges=line_ranges,
        full_file=full_file,
    )

    trees_by_file: dict[str, ast.AST] = {}
    orig_unparsed_by_file: dict[str, str] = {}
    candidate_queues: list[list[tuple[str, str, _SiteInfo, str]]] = []

    for rel, target_lines in lines_by_file.items():
        source_text = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(source_text)
        scanner = _AstSiteEngine(target_site_id=None)
        scanner.run(tree)
        norm_path = _normalize_rel_path(rel)
        module_name = path_to_module_name(norm_path)
        items: list[tuple[str, str, _SiteInfo, str]] = []
        for site in scanner.sites:
            if target_lines is not None and site.line_no not in target_lines:
                continue
            mutant_id = f"{norm_path}:{site.line_no}:{site.site_id}:{site.operator}"
            items.append((norm_path, module_name, site, mutant_id))
        if items:
            trees_by_file[norm_path] = tree
            orig_unparsed_by_file[norm_path] = ast.unparse(tree)
            items.sort(key=lambda it: (_OPERATOR_PRIORITY.get(it[2].operator, 99), it[2].line_no, it[3]))
            candidate_queues.append(items)

    selected_items: list[tuple[str, str, _SiteInfo, str]] = []
    if max_mutants > 0:
        idx = 0
        while len(selected_items) < max_mutants and candidate_queues:
            next_queues: list[list[tuple[str, str, _SiteInfo, str]]] = []
            for q in candidate_queues:
                if len(selected_items) >= max_mutants:
                    break
                if idx < len(q):
                    selected_items.append(q[idx])
                if idx + 1 < len(q):
                    next_queues.append(q)
            candidate_queues = next_queues if len(selected_items) < max_mutants else []
            idx += 1

    if not selected_items:
        return root, [], orig_unparsed_by_file, {}

    selected: list[MutantSpec] = []
    selected_files: list[str] = []
    seen_files: set[str] = set()
    for norm_path, module_name, site, mutant_id in selected_items:
        mutated_tree = copy.deepcopy(trees_by_file[norm_path])
        _AstSiteEngine(target_site_id=site.site_id).run(mutated_tree)
        selected.append(
            MutantSpec(
                mutant_id=mutant_id,
                module_name=module_name,
                file_path=norm_path,
                line_no=site.line_no,
                operator=site.operator,
                description=site.description,
                mutated_code=ast.unparse(mutated_tree),
            )
        )
        if norm_path not in seen_files:
            seen_files.add(norm_path)
            selected_files.append(norm_path)

    explicit_tests = [_normalize_rel_path(t) for t in test_targets] if test_targets else None
    if explicit_tests is not None:
        tests_by_file = {rel: list(explicit_tests) for rel in selected_files}
    else:
        tests_by_file = discover_bot_tests_by_file(root, selected_files)
    return root, selected, orig_unparsed_by_file, tests_by_file


async def run_diff_mutation(
    repo_root: Path,
    *,
    diff_text: str = "",
    target_files: Sequence[str] | None = None,
    line_ranges: dict[str, set[int]] | None = None,
    full_file: bool = False,
    test_targets: Sequence[str] | None = None,
    max_mutants: int = 40,
    threshold: float = 0.80,
    min_mutants_for_gate: int = 5,
    timeout_per_mutant: float = 20.0,
    max_workers: int = 8,
    python_executable: str | None = None,
    skip_baseline: bool = False,
    skip_baseline_check: bool = False,
) -> DiffMutationReport:
    """Execute diff-scoped AST mutation testing using Windows Zero-Copy Shadow Overlays."""
    started = time.perf_counter()
    python_exe = python_executable or sys.executable
    worker_count = max(1, min(8, int(max_workers)))

    root, selected, orig_unparsed_by_file, tests_by_file = await asyncio.to_thread(
        _prepare_mutation_plan,
        repo_root,
        diff_text=diff_text,
        target_files=target_files,
        line_ranges=line_ranges,
        full_file=full_file,
        test_targets=test_targets,
        max_mutants=max_mutants,
    )
    if not selected:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return compute_mutation_report(
            [],
            threshold=threshold,
            min_mutants_for_gate=min_mutants_for_gate,
            duration_ms=elapsed_ms,
        )

    results_by_idx: dict[int, MutantResult] = {}
    runnable: list[tuple[int, MutantSpec, tuple[str, ...]]] = []

    for idx, spec in enumerate(selected):
        if spec.mutated_code == orig_unparsed_by_file.get(spec.file_path):
            results_by_idx[idx] = MutantResult(
                mutant_id=spec.mutant_id,
                file_path=spec.file_path,
                line_no=spec.line_no,
                operator=spec.operator,
                description=spec.description,
                status="equivalent_skipped",
                duration_ms=0.0,
            )
            continue
        file_tests = tuple(tests_by_file.get(spec.file_path, []))
        if not file_tests:
            results_by_idx[idx] = MutantResult(
                mutant_id=spec.mutant_id,
                file_path=spec.file_path,
                line_no=spec.line_no,
                operator=spec.operator,
                description=spec.description,
                status="survived",
                duration_ms=0.0,
                error_excerpt="No matching tests discovered",
            )
            continue
        runnable.append((idx, spec, file_tests))

    baseline_cache: dict[tuple[str, ...], tuple[bool, str]] = {}
    any_baseline_failed = False
    baseline_env = _build_pytest_env(root)
    baseline_timeout = max(timeout_per_mutant * 3.0, 30.0)
    baseline_semaphore = asyncio.Semaphore(worker_count)
    unique_test_tuples = list(dict.fromkeys(item[2] for item in runnable))

    async def _check_baseline(file_tests_tuple: tuple[str, ...]) -> tuple[tuple[str, ...], bool, str]:
        async with baseline_semaphore:
            rc, excerpt = await _run_pytest_subprocess(
                python_exe,
                root,
                file_tests_tuple,
                baseline_env,
                baseline_timeout,
            )
            return file_tests_tuple, rc == 0, excerpt or f"exit code {rc}"

    if skip_baseline or skip_baseline_check:
        for file_tests_tuple in unique_test_tuples:
            baseline_cache[file_tests_tuple] = (True, "skipped (pre-verified)")
    elif unique_test_tuples:
        baseline_results = await asyncio.gather(*(_check_baseline(ft) for ft in unique_test_tuples))
        for file_tests_tuple, ok, detail in baseline_results:
            if not ok:
                any_baseline_failed = True
            baseline_cache[file_tests_tuple] = (ok, detail)

    semaphore = asyncio.Semaphore(worker_count)
    tasks: list[tuple[int, asyncio.Task[MutantResult]]] = []
    for idx, spec, file_tests_tuple in runnable:
        ok, excerpt = baseline_cache[file_tests_tuple]
        if not ok:
            results_by_idx[idx] = MutantResult(
                mutant_id=spec.mutant_id,
                file_path=spec.file_path,
                line_no=spec.line_no,
                operator=spec.operator,
                description=spec.description,
                status="survived",
                duration_ms=0.0,
                error_excerpt=f"Baseline failed: {excerpt}",
            )
            continue
        task = asyncio.create_task(
            _run_single_mutant(spec, file_tests_tuple, root, python_exe, timeout_per_mutant, semaphore)
        )
        tasks.append((idx, task))

    if tasks:
        completed = await asyncio.gather(*(t for _, t in tasks))
        for (idx, _), res in zip(tasks, completed):
            results_by_idx[idx] = res

    ordered_results = [results_by_idx[i] for i in range(len(selected))]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    report = compute_mutation_report(
        ordered_results,
        threshold=threshold,
        min_mutants_for_gate=min_mutants_for_gate,
        duration_ms=elapsed_ms,
    )
    if any_baseline_failed:
        report.passed = False
    return report
