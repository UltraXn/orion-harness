"""Codebase symbol probing and domain glossary extraction for ASDD Stage 2."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

logger = logging.getLogger("orionXn.coding_harness.asdd.probe")


def extract_ast_symbols(file_path: Path) -> dict[str, str]:
    """Extract top-level class and function symbols with docstrings from a python file."""
    try:
        content = file_path.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(file_path))
    except Exception as exc:
        logger.debug("Failed to parse AST for %s: %s", file_path, exc)
        return {}

    symbols: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or f"Class defined in {file_path.name}"
            symbols[node.name] = doc.strip().split("\n")[0]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            doc = ast.get_docstring(node) or f"Function defined in {file_path.name}"
            symbols[node.name] = doc.strip().split("\n")[0]

    return symbols


def scan_codebase_symbols(
    workspace_root: Path | str,
    target_subdirs: list[str] | None = None,
    max_files: int = 100,
) -> dict[str, str]:
    """Scan python files in workspace to extract domain symbols and types."""
    root = Path(workspace_root)
    symbols: dict[str, str] = {}
    files_scanned = 0

    if target_subdirs is not None:
        dirs_to_check = [root / d for d in target_subdirs]
    else:
        ignored = {".venv", ".git", ".superpowers", "tests", "__pycache__", "worktrees", "build", "dist"}
        dirs_to_check = [d for d in root.iterdir() if d.is_dir() and d.name not in ignored]

    for dir_path in dirs_to_check:
        if not dir_path.exists():
            continue

        for py_file in dir_path.rglob("*.py"):
            if files_scanned >= max_files:
                break
            if "test" in py_file.name.lower() or "__pycache__" in str(py_file) or ".venv" in str(py_file):
                continue

            extracted = extract_ast_symbols(py_file)
            symbols.update(extracted)
            files_scanned += 1

    # Also scan root python files if count not exceeded
    for py_file in root.glob("*.py"):
        if files_scanned >= max_files:
            break
        extracted = extract_ast_symbols(py_file)
        symbols.update(extracted)
        files_scanned += 1

    return symbols


def build_grounded_glossary(
    symbols: dict[str, str],
    idea: str,
    extra_terms: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a grounded glossary by filtering codebase symbols relevant to the idea."""
    glossary: dict[str, str] = {}
    if extra_terms:
        glossary.update(extra_terms)

    idea_lower = idea.lower()
    idea_words = set(idea_lower.replace("-", " ").replace("_", " ").split())

    for symbol_name, description in symbols.items():
        sym_lower = symbol_name.lower()
        if sym_lower in idea_lower or any(word in sym_lower for word in idea_words if len(word) > 3):
            glossary[symbol_name] = description

    return glossary
