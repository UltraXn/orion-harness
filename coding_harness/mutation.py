"""AST-based mutation testing engine delegating to zero-copy diff-scoped mutation."""

from __future__ import annotations

import ast
import copy
import logging
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coding_harness.contracts import MutationReport
from coding_harness.safety import is_readonly_or_config_path
from coding_harness.testing.diff_mutation import run_diff_mutation

logger = logging.getLogger("orionXn.coding_harness.mutation")

_PYTEST_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "-k",
        "-m",
        "-o",
        "-p",
        "-W",
        "--basetemp",
        "--confcutdir",
        "--cov",
        "--cov-config",
        "--cov-report",
        "--ignore",
        "--ignore-glob",
        "--junitxml",
        "--log-file",
        "--maxfail",
        "--override-ini",
        "--rootdir",
        "--tb",
    }
)


class MutationSiteScanner(ast.NodeVisitor):
    """Scan an AST tree to find all candidate mutation sites."""

    def __init__(self) -> None:
        self.sites: list[dict[str, Any]] = []
        self._site_counter = 0

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Add):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "AddSub",
                    "lineno": node.lineno,
                    "target_op": "Sub",
                }
            )
            self._site_counter += 1
        elif isinstance(node.op, ast.Sub):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "AddSub",
                    "lineno": node.lineno,
                    "target_op": "Add",
                }
            )
            self._site_counter += 1
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for idx, op in enumerate(node.ops):
            if isinstance(op, ast.Eq):
                self.sites.append(
                    {
                        "site_id": f"s_{self._site_counter}",
                        "operator": "EqNotEq",
                        "lineno": node.lineno,
                        "op_index": idx,
                        "target_op": "NotEq",
                    }
                )
                self._site_counter += 1
            elif isinstance(op, ast.NotEq):
                self.sites.append(
                    {
                        "site_id": f"s_{self._site_counter}",
                        "operator": "EqNotEq",
                        "lineno": node.lineno,
                        "op_index": idx,
                        "target_op": "Eq",
                    }
                )
                self._site_counter += 1
            elif isinstance(op, ast.Lt):
                self.sites.append(
                    {
                        "site_id": f"s_{self._site_counter}",
                        "operator": "LtGtE",
                        "lineno": node.lineno,
                        "op_index": idx,
                        "target_op": "GtE",
                    }
                )
                self._site_counter += 1
            elif isinstance(op, ast.GtE):
                self.sites.append(
                    {
                        "site_id": f"s_{self._site_counter}",
                        "operator": "LtGtE",
                        "lineno": node.lineno,
                        "op_index": idx,
                        "target_op": "Lt",
                    }
                )
                self._site_counter += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if isinstance(node.op, ast.And):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "AndOr",
                    "lineno": node.lineno,
                    "target_op": "Or",
                }
            )
            self._site_counter += 1
        elif isinstance(node.op, ast.Or):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "AndOr",
                    "lineno": node.lineno,
                    "target_op": "And",
                }
            )
            self._site_counter += 1
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, bool):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "TrueFalse",
                    "lineno": node.lineno,
                    "target_val": not node.value,
                }
            )
            self._site_counter += 1
        elif isinstance(node.value, int | float) and not isinstance(node.value, bool):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "NumInc",
                    "lineno": node.lineno,
                    "target_val": node.value + 1,
                }
            )
            self._site_counter += 1
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None and not (isinstance(node.value, ast.Constant) and node.value.value is None):
            self.sites.append(
                {
                    "site_id": f"s_{self._site_counter}",
                    "operator": "ReturnNone",
                    "lineno": node.lineno,
                }
            )
            self._site_counter += 1
        self.generic_visit(node)


class ASTMutator(ast.NodeTransformer):
    """Mutate a single target site in an AST tree."""

    def __init__(self, target_site_id: str) -> None:
        self.target_site_id = target_site_id
        self._site_counter = 0

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if isinstance(node.op, ast.Add | ast.Sub):
            cur_id = f"s_{self._site_counter}"
            self._site_counter += 1
            if cur_id == self.target_site_id:
                new_op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
                return ast.copy_location(ast.BinOp(left=node.left, op=new_op, right=node.right), node)
        return self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        new_ops = list(node.ops)
        modified = False
        for idx, op in enumerate(node.ops):
            if isinstance(op, ast.Eq | ast.NotEq | ast.Lt | ast.GtE):
                cur_id = f"s_{self._site_counter}"
                self._site_counter += 1
                if cur_id == self.target_site_id:
                    if isinstance(op, ast.Eq):
                        new_ops[idx] = ast.NotEq()
                    elif isinstance(op, ast.NotEq):
                        new_ops[idx] = ast.Eq()
                    elif isinstance(op, ast.Lt):
                        new_ops[idx] = ast.GtE()
                    elif isinstance(op, ast.GtE):
                        new_ops[idx] = ast.Lt()
                    modified = True
        if modified:
            return ast.copy_location(
                ast.Compare(left=node.left, ops=new_ops, comparators=node.comparators),
                node,
            )
        return self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        if isinstance(node.op, ast.And | ast.Or):
            cur_id = f"s_{self._site_counter}"
            self._site_counter += 1
            if cur_id == self.target_site_id:
                new_op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                return ast.copy_location(ast.BoolOp(op=new_op, values=node.values), node)
        return self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool):
            cur_id = f"s_{self._site_counter}"
            self._site_counter += 1
            if cur_id == self.target_site_id:
                return ast.copy_location(ast.Constant(value=not node.value), node)
        elif isinstance(node.value, int | float) and not isinstance(node.value, bool):
            cur_id = f"s_{self._site_counter}"
            self._site_counter += 1
            if cur_id == self.target_site_id:
                return ast.copy_location(ast.Constant(value=node.value + 1), node)
        return self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> ast.AST:
        if node.value is not None and not (isinstance(node.value, ast.Constant) and node.value.value is None):
            cur_id = f"s_{self._site_counter}"
            self._site_counter += 1
            if cur_id == self.target_site_id:
                return ast.copy_location(ast.Return(value=ast.Constant(value=None)), node)
        return self.generic_visit(node)


def generate_mutants_for_source(source_text: str, filename: str) -> list[dict[str, Any]]:
    """Generate all possible mutant AST representations for given source text."""
    try:
        tree = ast.parse(source_text, filename=filename)
    except SyntaxError:
        return []

    scanner = MutationSiteScanner()
    scanner.visit(tree)

    mutants: list[dict[str, Any]] = []
    for site in scanner.sites:
        tree_copy = copy.deepcopy(tree)
        mutator = ASTMutator(target_site_id=site["site_id"])
        mutated_tree = mutator.visit(tree_copy)
        ast.fix_missing_locations(mutated_tree)
        try:
            mutated_code = ast.unparse(mutated_tree)
            mutants.append(
                {
                    "mutant_id": f"{filename}:{site['lineno']}:{site['operator']}",
                    "file_path": filename,
                    "line_no": site["lineno"],
                    "operator": site["operator"],
                    "mutated_code": mutated_code,
                }
            )
        except Exception as e:
            logger.debug(f"Failed to unparse mutant {site}: {e}")
    return mutants


def _venv_python_candidates(root: Path) -> tuple[Path, ...]:
    win = root / ".venv" / "Scripts" / "python.exe"
    posix = root / ".venv" / "bin" / "python"
    return (win, posix) if os.name == "nt" else (posix, win)


def _resolve_python_executable(workdir: Path) -> str:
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


def _strip_outer_quotes(token: str) -> str:
    stripped = token.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {'"', "'"}:
        return stripped[1:-1]
    return stripped


def _tokenize_command(cmd: list[str] | str) -> list[str]:
    if isinstance(cmd, str):
        raw_tokens = shlex.split(cmd, posix=(os.name != "nt"))
    else:
        raw_tokens = [str(arg) for arg in cmd]
    return [tok for tok in (_strip_outer_quotes(t) for t in raw_tokens) if tok]


def _normalize_target_arg(root_resolved: Path, token: str) -> str | None:
    path_part, sep, node_suffix = token.partition("::")
    if not path_part:
        return None
    candidate = Path(path_part)
    if candidate.is_absolute():
        try:
            rel_path = candidate.resolve().relative_to(root_resolved).as_posix()
        except ValueError:
            if not path_part.endswith(".py"):
                return None
            rel_path = path_part
    else:
        if not path_part.endswith(".py") and not (root_resolved / path_part).exists():
            return None
        rel_path = path_part.replace("\\", "/")
    return f"{rel_path}{sep}{node_suffix}" if sep else rel_path


def _extract_pytest_targets(
    worktree: Path,
    test_commands: Sequence[list[str] | str],
) -> list[str]:
    """Extract pytest file or directory targets safely from argv lists or shell strings."""
    root_resolved = Path(worktree).resolve()
    targets: list[str] = []
    seen: set[str] = set()

    for cmd in test_commands:
        tokens = _tokenize_command(cmd)
        if not tokens:
            continue
        pytest_idx = next((idx for idx, tok in enumerate(tokens) if Path(tok).stem.lower() == "pytest"), None)
        if pytest_idx is not None:
            scan_tokens = tokens[pytest_idx + 1 :]
        elif Path(tokens[0]).stem.lower().startswith("python"):
            scan_tokens = tokens[1:]
            if len(scan_tokens) >= 2 and scan_tokens[0] == "-m":
                scan_tokens = scan_tokens[2:]
        else:
            scan_tokens = tokens

        idx = 0
        while idx < len(scan_tokens):
            tok = scan_tokens[idx]
            if tok == "--":
                idx += 1
                continue
            if tok.startswith("-"):
                idx += 2 if tok in _PYTEST_VALUE_FLAGS else 1
                continue
            normalized = _normalize_target_arg(root_resolved, tok)
            if normalized and normalized not in seen:
                seen.add(normalized)
                targets.append(normalized)
            idx += 1

    return targets


def _is_test_source_path(rel_path: Path) -> bool:
    parts = rel_path.parts
    if not parts:
        return True
    if parts[0] == "tests" or "tests" in parts[:-1]:
        return True
    name = parts[-1]
    return name == "conftest.py" or name.endswith("_test.py") or (len(parts) == 1 and name.startswith("test_"))


async def run_mutation_analysis(
    worktree: Path,
    changed_files: list[str],
    test_commands: list[list[str]] | list[str],
    max_mutants: int = 25,
    timeout_per_mutant: float = 15.0,
    max_workers: int = 6,
    *,
    diff_text: str = "",
    threshold: float = 0.80,
    min_mutants_for_gate: int = 5,
) -> MutationReport:
    """Analyze AST mutation score over changed files via zero-copy diff-scoped mutation."""
    root = Path(worktree)
    if not changed_files or not test_commands:
        return MutationReport(
            total_mutants=0,
            killed_mutants=0,
            survived_mutants=0,
            timeout_mutants=0,
            score=1.0,
            results=[],
            gate_enforced=False,
            passed=True,
            threshold=threshold,
        )

    candidates: list[str] = []
    for rel_str in changed_files:
        p = Path(rel_str)
        if not p.name.endswith(".py"):
            continue
        if _is_test_source_path(p) or is_readonly_or_config_path(p):
            continue
        full_path = root / p
        if full_path.exists() and full_path.is_file():
            candidates.append(p.as_posix())

    if not candidates:
        return MutationReport(
            total_mutants=0,
            killed_mutants=0,
            survived_mutants=0,
            timeout_mutants=0,
            score=1.0,
            results=[],
            gate_enforced=False,
            passed=True,
            threshold=threshold,
        )

    extracted_targets = _extract_pytest_targets(root, test_commands)
    diff_report = await run_diff_mutation(
        root,
        diff_text=diff_text,
        target_files=candidates,
        full_file=not bool(diff_text.strip()),
        test_targets=extracted_targets or None,
        max_mutants=max_mutants,
        threshold=threshold,
        min_mutants_for_gate=min_mutants_for_gate,
        timeout_per_mutant=timeout_per_mutant,
        max_workers=max_workers,
        python_executable=_resolve_python_executable(root),
    )
    return diff_report.to_harness_report()
