"""Async filesystem, hashline-editing, search, and atomic diff primitives for the coding harness."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import os
import re
import shutil
import tempfile
import weakref
from pathlib import Path
from typing import Any

from coding_harness.hashline import compute_line_hash
from coding_harness.review.diff import FileDiff, Hunk, parse_diff

from .safety import (
    SecurityViolationError,
    is_protected_path,
    redact_secrets,
    run_safe_subprocess,
    safe_workspace_path,
    validate_writable_path,
)

_WALK_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        ".worktrees",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    }
)

_LOOP_PATH_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_PATH_LOCKS: dict[str, asyncio.Lock] = {}


def _norm_lock_key(resolved: Path) -> str:
    return os.path.normcase(str(resolved))


def _get_path_lock(resolved: Path) -> asyncio.Lock:
    """Return a per-resolved-path asyncio.Lock scoped to the active event loop."""
    key = _norm_lock_key(resolved)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        lock = _FALLBACK_PATH_LOCKS.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _FALLBACK_PATH_LOCKS[key] = lock
        return lock

    loop_locks = _LOOP_PATH_LOCKS.get(loop)
    if loop_locks is None:
        loop_locks = {}
        _LOOP_PATH_LOCKS[loop] = loop_locks
    lock = loop_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        loop_locks[key] = lock
    return lock


def _is_valid_int(value: Any, *, min_value: int = 1) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= min_value


def _read_raw_text_and_style(target: Path) -> tuple[str, list[str], str, bool]:
    """Read raw UTF-8 text preserving line endings and detect (newline, ends_with_newline)."""
    raw_bytes = target.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    crlf_count = raw_text.count("\r\n")
    lf_count = raw_text.count("\n") - crlf_count
    newline = "\r\n" if crlf_count > 0 and crlf_count >= lf_count else "\n"
    ends_with_newline = raw_text.endswith("\n")
    lines = raw_text.splitlines()
    return raw_text, lines, newline, ends_with_newline


def _render_lines(lines: list[str], newline: str, *, ends_with_newline: bool, was_empty: bool) -> str:
    if not lines:
        return ""
    text = newline.join(lines)
    if ends_with_newline or was_empty:
        text += newline
    return text


def _atomic_write_text(target: Path, content: str) -> None:
    """Write UTF-8 text atomically via temp file + fsync + os.replace."""
    data = content.encode("utf-8")
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
            mode="wb",
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def _sync_read_hashlines(
    workdir: Path,
    rel_path: str,
    start_line: int,
    max_lines: int,
) -> dict[str, Any]:
    workdir_resolved = Path(workdir).resolve()
    target = safe_workspace_path(workdir_resolved, rel_path)
    rel_posix = target.relative_to(workdir_resolved).as_posix()

    if not target.is_file():
        return {"ok": False, "error": f"File not found: {rel_posix}"}

    raw_bytes = target.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    lines = raw_text.splitlines()
    total_lines = len(lines)

    if total_lines == 0 or start_line > total_lines:
        return {
            "ok": True,
            "path": rel_posix,
            "total_lines": total_lines,
            "start_line": start_line,
            "end_line": 0,
            "content": "",
        }

    end_line = min(start_line + max_lines - 1, total_lines)
    formatted = [
        f"L{idx}:{compute_line_hash(lines[idx - 1])} | {lines[idx - 1]}" for idx in range(start_line, end_line + 1)
    ]
    redacted = redact_secrets("\n".join(formatted))
    return {
        "ok": True,
        "path": rel_posix,
        "total_lines": total_lines,
        "start_line": start_line,
        "end_line": end_line,
        "content": redacted,
    }


async def read_hashlines(
    workdir: Path,
    rel_path: str,
    *,
    start_line: int = 1,
    max_lines: int = 200,
) -> dict[str, Any]:
    """Read a workspace file as deterministic `L{no}:{hash3} | {line}` entries with secret redaction."""
    if not _is_valid_int(start_line, min_value=1):
        return {"ok": False, "error": f"start_line must be an int >= 1 (got {start_line!r})"}
    if not _is_valid_int(max_lines, min_value=1):
        return {"ok": False, "error": f"max_lines must be an int >= 1 (got {max_lines!r})"}

    # Validate path eagerly so SecurityViolationError always raises deterministically.
    await asyncio.to_thread(safe_workspace_path, workdir, rel_path)
    return await asyncio.to_thread(_sync_read_hashlines, workdir, rel_path, start_line, max_lines)


def _validate_hashline_edit_shape(edits: list[dict[str, Any]]) -> str | None:
    if not isinstance(edits, list):
        return "Edits must be a list of edit operations"

    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            return f"Edit at index {idx} must be a dictionary"
        s_line = edit.get("start_line")
        if not _is_valid_int(s_line, min_value=1):
            return f"Edit at index {idx} has invalid or missing 'start_line'"
        if not isinstance(edit.get("start_hash"), str):
            return f"Edit at index {idx} has invalid or missing 'start_hash'"
        e_line = edit.get("end_line")
        if e_line is not None and not _is_valid_int(e_line, min_value=1):
            return f"Edit at index {idx} has invalid 'end_line'"
        e_hash = edit.get("end_hash")
        if e_hash is not None and not isinstance(e_hash, str):
            return f"Edit at index {idx} has invalid 'end_hash'"
        new_content = edit.get("new_content", "")
        if not isinstance(new_content, str):
            return f"Edit at index {idx} has non-string 'new_content'"

    ranges: list[tuple[int, int]] = []
    for edit in edits:
        s = int(edit["start_line"])
        e_raw = edit.get("end_line")
        end_val = s if e_raw is None else int(e_raw)
        if end_val < s:
            return f"Invalid line range: start_line {s} > end_line {end_val}"
        ranges.append((s, end_val))

    ranges.sort(key=lambda r: (r[0], r[1]))
    max_end = -1
    for s, e in ranges:
        if s <= max_end:
            return "Overlapping edit ranges detected"
        max_end = max(max_end, e)
    return None


def _validate_single_line_hash(line_no: int, expected_hash: str, lines: list[str]) -> str | None:
    if line_no < 1 or line_no > len(lines):
        return (
            f"Hash mismatch at line {line_no}: expected '{expected_hash}', "
            "got '<missing>' (content: '<line out of range>')"
        )
    actual_line = lines[line_no - 1]
    actual_hash = compute_line_hash(actual_line)
    if expected_hash.lower() != actual_hash.lower():
        return (
            f"Hash mismatch at line {line_no}: expected '{expected_hash}', "
            f"got '{actual_hash}' (content: {actual_line[:60]!r})"
        )
    return None


def _validate_hashline_edits(edits: list[dict[str, Any]], lines: list[str]) -> str | None:
    shape_err = _validate_hashline_edit_shape(edits)
    if shape_err:
        return shape_err

    total = len(lines)
    for edit in edits:
        s_line: int = edit["start_line"]
        s_hash: str = edit["start_hash"]
        e_line: int | None = edit.get("end_line")
        e_hash: str | None = edit.get("end_hash")

        if total == 0:
            if s_line != 1 or s_hash != "":
                return (
                    f"Empty-file insertion requires start_line=1 and start_hash='' "
                    f"(got start_line={s_line}, start_hash={s_hash!r})"
                )
            if e_line is not None and e_line != 1:
                return f"Empty-file insertion requires end_line=1 or None (got {e_line})"
            if e_hash not in (None, ""):
                return f"Empty-file insertion requires end_hash='' or None (got {e_hash!r})"
            continue

        if s_line == total + 1:
            if s_hash != "":
                return f"EOF append at line {s_line} requires start_hash='' (got {s_hash!r})"
            if e_line is not None and e_line != s_line:
                return f"EOF append at line {s_line} requires end_line=={s_line} or None (got {e_line})"
            if e_hash not in (None, ""):
                return f"EOF append requires end_hash='' or None (got {e_hash!r})"
            continue

        err = _validate_single_line_hash(s_line, s_hash, lines)
        if err:
            return err

        if e_line is not None and e_line != s_line:
            if e_line > total:
                return (
                    f"Hash mismatch at line {e_line}: expected {e_hash!r}, "
                    "got '<missing>' (content: '<line out of range>')"
                )
            if e_hash is not None:
                err = _validate_single_line_hash(e_line, e_hash, lines)
                if err:
                    return err

    return None


def _sync_edit_hashlines(
    workdir: Path,
    rel_path: str,
    edits: list[dict[str, Any]],
    *,
    readonly_paths: list[str] | None = None,
) -> dict[str, Any]:
    workdir_resolved = Path(workdir).resolve()
    target = validate_writable_path(workdir_resolved, rel_path, readonly_paths=readonly_paths)
    rel_posix = target.relative_to(workdir_resolved).as_posix()

    if not target.is_file():
        return {"ok": False, "error": f"File not found: {rel_posix}"}

    try:
        _raw, lines, newline, ends_with_newline = _read_raw_text_and_style(target)
    except Exception as exc:
        return {"ok": False, "error": f"Could not read file {rel_posix}: {exc}"}

    validation_error = _validate_hashline_edits(edits, lines)
    if validation_error:
        return {"ok": False, "error": validation_error}

    if not edits:
        return {"ok": True, "path": rel_posix, "edits_applied": 0, "new_total_lines": len(lines)}

    was_empty = len(lines) == 0
    new_lines = list(lines)
    sorted_edits = sorted(edits, key=lambda e: e["start_line"], reverse=True)
    for edit in sorted_edits:
        s = int(edit["start_line"])
        e_raw = edit.get("end_line")
        e = s if e_raw is None else int(e_raw)
        new_content: str = edit.get("new_content", "")
        replacement = [] if new_content == "" else new_content.splitlines()
        new_lines[s - 1 : e] = replacement

    output_text = _render_lines(new_lines, newline, ends_with_newline=ends_with_newline, was_empty=was_empty)
    try:
        _atomic_write_text(target, output_text)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to write file {rel_posix}: {exc}"}

    return {
        "ok": True,
        "path": rel_posix,
        "edits_applied": len(edits),
        "new_total_lines": len(new_lines),
    }


async def edit_hashlines(
    workdir: Path,
    rel_path: str,
    edits: list[dict[str, Any]],
    *,
    readonly_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and atomically apply hashline edits while preserving CRLF/LF and trailing newline."""
    target = await asyncio.to_thread(validate_writable_path, workdir, rel_path, readonly_paths=readonly_paths)
    async with _get_path_lock(target):
        if readonly_paths is not None:
            return await asyncio.to_thread(
                _sync_edit_hashlines, workdir, rel_path, edits, readonly_paths=readonly_paths
            )
        return await asyncio.to_thread(_sync_edit_hashlines, workdir, rel_path, edits)


def _normalize_line_endings(content: str, newline: str) -> str:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if newline == "\r\n":
        normalized = normalized.replace("\n", "\r\n")
    return normalized


def _sync_create_file(
    workdir: Path,
    rel_path: str,
    content: str,
    overwrite: bool,
    newline: str,
    *,
    readonly_paths: list[str] | None = None,
) -> dict[str, Any]:
    workdir_resolved = Path(workdir).resolve()
    target = validate_writable_path(workdir_resolved, rel_path, readonly_paths=readonly_paths)
    rel_posix = target.relative_to(workdir_resolved).as_posix()

    if target.exists() and target.is_dir():
        return {"ok": False, "error": f"Target path is a directory: {rel_posix}"}
    if (target.exists() or target.is_symlink()) and not overwrite:
        return {"ok": False, "error": f"File already exists: {rel_posix}"}

    target.parent.mkdir(parents=True, exist_ok=True)
    reverified = validate_writable_path(workdir_resolved, rel_path, readonly_paths=readonly_paths)
    if reverified != target:
        raise SecurityViolationError(f"Parent directory resolution changed unexpectedly for {rel_posix!r}")

    normalized = _normalize_line_endings(content, newline)
    try:
        _atomic_write_text(target, normalized)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to create file {rel_posix}: {exc}"}

    return {
        "ok": True,
        "path": rel_posix,
        "bytes_written": len(normalized.encode("utf-8")),
        "total_lines": len(normalized.splitlines()),
    }


async def create_file(
    workdir: Path,
    rel_path: str,
    content: str,
    *,
    overwrite: bool = False,
    newline: str = "\n",
    readonly_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Safely create or overwrite a workspace file with atomic write and normalized line endings."""
    if not isinstance(content, str):
        return {"ok": False, "error": "content must be a string"}
    if newline not in ("\n", "\r\n"):
        return {"ok": False, "error": f"newline must be '\\n' or '\\r\\n' (got {newline!r})"}

    target = await asyncio.to_thread(validate_writable_path, workdir, rel_path, readonly_paths=readonly_paths)
    async with _get_path_lock(target):
        if readonly_paths is not None:
            return await asyncio.to_thread(
                _sync_create_file,
                workdir,
                rel_path,
                content,
                overwrite,
                newline,
                readonly_paths=readonly_paths,
            )
        return await asyncio.to_thread(_sync_create_file, workdir, rel_path, content, overwrite, newline)


def _match_glob_pattern(rel_posix: str, pattern: str | None) -> bool:
    if pattern is None:
        return True
    if fnmatch.fnmatch(rel_posix, pattern):
        return True
    if pattern.startswith("**/"):
        return fnmatch.fnmatch(rel_posix, pattern[3:])
    return False


def _sync_walk_workspace(workdir_resolved: Path) -> list[str]:
    found: list[str] = []
    for root_str, dir_names, file_names in os.walk(workdir_resolved, followlinks=False):
        root_path = Path(root_str)
        kept_dirs: list[str] = []
        for d in sorted(dir_names):
            if d in _WALK_SKIP_DIRS:
                continue
            dir_full = root_path / d
            if dir_full.is_symlink():
                continue
            rel_dir = dir_full.relative_to(workdir_resolved)
            if is_protected_path(rel_dir):
                continue
            kept_dirs.append(d)
        dir_names[:] = kept_dirs

        for fname in sorted(file_names):
            file_full = root_path / fname
            if file_full.is_symlink():
                continue
            rel_file = file_full.relative_to(workdir_resolved)
            if is_protected_path(rel_file):
                continue
            found.append(rel_file.as_posix())
    return found


def _sync_filter_existing_rel_paths(workdir_resolved: Path, candidates: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        cleaned = raw.strip().replace("\\", "/")
        if not cleaned:
            continue
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if cleaned in seen:
            continue
        rel = Path(cleaned)
        if is_protected_path(rel):
            continue
        full = workdir_resolved / rel
        if not full.is_file():
            continue
        try:
            resolved_full = full.resolve()
        except OSError:
            continue
        if not resolved_full.is_relative_to(workdir_resolved):
            continue
        if is_protected_path(resolved_full.relative_to(workdir_resolved)):
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _sync_check_workdir_and_git(workdir: Path) -> tuple[Path | None, bool, str | None]:
    try:
        resolved = Path(workdir).resolve()
    except OSError as exc:
        return None, False, f"Invalid workdir: {exc}"
    if not resolved.exists() or not resolved.is_dir():
        return None, False, f"Working directory does not exist: {resolved}"
    has_git = (resolved / ".git").exists()
    return resolved, has_git, None


async def list_files(
    workdir: Path,
    *,
    pattern: str | None = None,
    max_results: int = 500,
) -> dict[str, Any]:
    """List non-protected workspace files (.gitignore-aware when in a git repo) with optional glob cap."""
    if not _is_valid_int(max_results, min_value=1):
        return {"ok": False, "error": f"max_results must be an int >= 1 (got {max_results!r})"}

    workdir_resolved, has_git, err = await asyncio.to_thread(_sync_check_workdir_and_git, workdir)
    if workdir_resolved is None:
        return {"ok": False, "error": err or "Invalid workdir"}

    rel_paths: list[str] | None = None
    if has_git:
        try:
            rc, stdout, _stderr, _trunc = await run_safe_subprocess(
                ["git", "-c", "core.quotepath=false", "ls-files", "--cached", "--others", "--exclude-standard"],
                cwd=workdir_resolved,
                max_output_chars=512_000,
            )
            if rc == 0:
                rel_paths = await asyncio.to_thread(
                    _sync_filter_existing_rel_paths,
                    workdir_resolved,
                    stdout.splitlines(),
                )
        except Exception:
            rel_paths = None

    if rel_paths is None:
        rel_paths = await asyncio.to_thread(_sync_walk_workspace, workdir_resolved)

    matched = sorted(p for p in rel_paths if _match_glob_pattern(p, pattern))
    truncated = len(matched) > max_results
    capped = matched[:max_results]
    return {
        "ok": True,
        "files": capped,
        "count": len(capped),
        "truncated": truncated,
    }


def _parse_rg_output(stdout: str, max_matches: int) -> tuple[list[dict[str, Any]], bool]:
    matches: list[dict[str, Any]] = []
    truncated = False
    for raw_line in stdout.splitlines():
        if not raw_line:
            continue
        parts = raw_line.split(":", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        rel_raw, line_str, text = parts
        norm_path = rel_raw.replace("\\", "/")
        if norm_path.startswith("./"):
            norm_path = norm_path[2:]
        if is_protected_path(Path(norm_path)):
            continue
        if len(matches) >= max_matches:
            truncated = True
            break
        matches.append(
            {
                "path": norm_path,
                "line": int(line_str),
                "text": redact_secrets(text),
            }
        )
    return matches, truncated


def _sync_python_grep(
    workdir_resolved: Path,
    rel_files: list[str],
    query: str,
    *,
    compiled_re: re.Pattern[str] | None,
    case_sensitive: bool,
    max_matches: int,
) -> tuple[list[dict[str, Any]], bool]:
    matches: list[dict[str, Any]] = []
    needle = query if case_sensitive else query.lower()

    for rel_posix in rel_files:
        if is_protected_path(Path(rel_posix)):
            continue
        full = workdir_resolved / rel_posix
        if not full.is_file():
            continue
        try:
            raw_bytes = full.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:8192]:
            continue
        text = raw_bytes.decode("utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            if compiled_re is not None:
                matched = compiled_re.search(line) is not None
            else:
                haystack = line if case_sensitive else line.lower()
                matched = needle in haystack
            if not matched:
                continue
            if len(matches) >= max_matches:
                return matches, True
            matches.append(
                {
                    "path": rel_posix,
                    "line": idx,
                    "text": redact_secrets(line),
                }
            )
    return matches, False


async def search_grep(
    workdir: Path,
    query: str,
    *,
    glob: str | None = None,
    regex: bool = False,
    case_sensitive: bool = True,
    max_matches: int = 100,
) -> dict[str, Any]:
    """Search workspace files using ripgrep (when available) or pure-Python fallback, redacting secrets."""
    if not isinstance(query, str) or not query:
        return {"ok": False, "error": "Query cannot be empty"}
    if not _is_valid_int(max_matches, min_value=1):
        return {"ok": False, "error": f"max_matches must be an int >= 1 (got {max_matches!r})"}

    compiled_re: re.Pattern[str] | None = None
    if regex:
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            compiled_re = re.compile(query, flags)
        except re.error as exc:
            return {"ok": False, "error": f"Invalid regex: {exc}"}

    workdir_resolved, _has_git, err = await asyncio.to_thread(_sync_check_workdir_and_git, workdir)
    if workdir_resolved is None:
        return {"ok": False, "error": err or "Invalid workdir"}

    rg_bin = await asyncio.to_thread(shutil.which, "rg")
    if rg_bin:
        argv: list[str] = [
            "rg",
            "--line-number",
            "--no-heading",
            "--color=never",
            "--max-count",
            str(max_matches + 1),
        ]
        if not regex:
            argv.append("--fixed-strings")
        if not case_sensitive:
            argv.append("-i")
        if glob:
            argv.extend(["--glob", glob])
        argv.extend(["--", query, "."])
        try:
            rc, stdout, _stderr, _trunc = await run_safe_subprocess(
                argv,
                cwd=workdir_resolved,
                max_output_chars=512_000,
            )
            if rc in (0, 1):
                matches, truncated = _parse_rg_output(stdout, max_matches)
                return {
                    "ok": True,
                    "matches": matches,
                    "count": len(matches),
                    "truncated": truncated or _trunc,
                }
        except Exception:
            pass

    listed = await list_files(workdir_resolved, pattern=glob, max_results=5000)
    if not listed.get("ok"):
        return listed
    matches, truncated = await asyncio.to_thread(
        _sync_python_grep,
        workdir_resolved,
        listed["files"],
        query,
        compiled_re=compiled_re,
        case_sensitive=case_sensitive,
        max_matches=max_matches,
    )
    return {
        "ok": True,
        "matches": matches,
        "count": len(matches),
        "truncated": truncated,
    }


def _validate_hunk_counts(hunk: Hunk, rel_posix: str) -> str | None:
    old_seen = sum(1 for dl in hunk.lines if dl.kind in (" ", "-"))
    new_seen = sum(1 for dl in hunk.lines if dl.kind in (" ", "+"))
    if old_seen != hunk.old_count or new_seen != hunk.new_count:
        return (
            f"Malformed or truncated hunk in {rel_posix} at -{hunk.old_start},{hunk.old_count} "
            f"+{hunk.new_start},{hunk.new_count}"
        )
    return None


def _apply_hunks_to_lines(
    orig_lines: list[str],
    hunks: list[Hunk],
    rel_posix: str,
) -> tuple[list[str] | None, str | None]:
    result_lines: list[str] = []
    cursor = 0

    for hunk in hunks:
        count_err = _validate_hunk_counts(hunk, rel_posix)
        if count_err:
            return None, count_err

        idx = hunk.old_start if hunk.old_count == 0 else hunk.old_start - 1
        if idx < cursor:
            return None, f"Overlapping or out-of-order hunk in {rel_posix} at line {hunk.old_start}"
        if idx < 0 or idx > len(orig_lines):
            return None, f"Hunk start line {hunk.old_start} out of range for {rel_posix} ({len(orig_lines)} lines)"

        result_lines.extend(orig_lines[cursor:idx])
        pos = idx
        for dl in hunk.lines:
            if dl.kind == " ":
                if pos >= len(orig_lines) or orig_lines[pos] != dl.text:
                    actual = orig_lines[pos] if pos < len(orig_lines) else "<EOF>"
                    return (
                        None,
                        f"Context mismatch in {rel_posix} at line {pos + 1}: expected {dl.text!r}, got {actual!r}",
                    )
                result_lines.append(orig_lines[pos])
                pos += 1
            elif dl.kind == "-":
                if pos >= len(orig_lines) or orig_lines[pos] != dl.text:
                    actual = orig_lines[pos] if pos < len(orig_lines) else "<EOF>"
                    return (
                        None,
                        f"Removal mismatch in {rel_posix} at line {pos + 1}: expected {dl.text!r}, got {actual!r}",
                    )
                pos += 1
            elif dl.kind == "+":
                result_lines.append(dl.text)
        cursor = pos

    result_lines.extend(orig_lines[cursor:])
    return result_lines, None


def _resolve_diff_targets(
    workdir_resolved: Path,
    file_diffs: list[FileDiff],
    readonly_paths: list[str] | None = None,
) -> tuple[list[tuple[FileDiff, Path | None, Path | None]], str | None]:
    resolved_items: list[tuple[FileDiff, Path | None, Path | None]] = []
    seen_targets: set[str] = set()
    for fd in file_diffs:
        if fd.is_binary:
            return [], f"Binary diffs are not supported ({fd.path or '<unknown>'})"
        if not fd.path:
            return [], "Diff entry is missing a target file path"
        if not fd.hunks and fd.status not in ("deleted", "renamed"):
            return [], f"Diff entry for {fd.path} contains no hunks"

        old_target: Path | None = None
        new_target: Path | None = None
        if fd.status == "added":
            if not fd.new_path:
                return [], "Added diff entry is missing new_path"
            new_target = validate_writable_path(workdir_resolved, fd.new_path, readonly_paths=readonly_paths)
        elif fd.status == "deleted":
            if not fd.old_path:
                return [], "Deleted diff entry is missing old_path"
            old_target = validate_writable_path(workdir_resolved, fd.old_path, readonly_paths=readonly_paths)
        elif fd.status == "renamed":
            if not fd.old_path or not fd.new_path:
                return [], "Renamed diff entry is missing old_path or new_path"
            old_target = validate_writable_path(workdir_resolved, fd.old_path, readonly_paths=readonly_paths)
            new_target = validate_writable_path(workdir_resolved, fd.new_path, readonly_paths=readonly_paths)
        else:
            rel = fd.new_path or fd.old_path
            if not rel:
                return [], "Modified diff entry is missing file path"
            old_target = validate_writable_path(workdir_resolved, rel, readonly_paths=readonly_paths)
            new_target = old_target

        entry_keys = {_norm_lock_key(candidate) for candidate in (old_target, new_target) if candidate is not None}
        if entry_keys & seen_targets:
            return [], f"Duplicate target file in diff: {fd.path}"
        seen_targets.update(entry_keys)

        resolved_items.append((fd, old_target, new_target))
    return resolved_items, None


def _plan_diff_operations(
    workdir_resolved: Path,
    resolved_items: list[tuple[FileDiff, Path | None, Path | None]],
) -> tuple[list[tuple[str, Path | None, Path | None, str, str]], list[str], int, str | None]:
    operations: list[tuple[str, Path | None, Path | None, str, str]] = []
    modified_paths: list[str] = []
    total_hunks = 0

    for fd, old_target, new_target in resolved_items:
        rel_posix = (new_target or old_target).relative_to(workdir_resolved).as_posix()  # type: ignore[union-attr]
        total_hunks += len(fd.hunks)

        if fd.status == "added":
            assert new_target is not None
            if new_target.exists() or new_target.is_symlink():
                return [], [], 0, f"Target file already exists for new-file diff: {rel_posix}"
            new_lines: list[str] = []
            for hunk in fd.hunks:
                count_err = _validate_hunk_counts(hunk, rel_posix)
                if count_err:
                    return [], [], 0, count_err
                if hunk.old_count != 0 or any(dl.kind != "+" for dl in hunk.lines):
                    return [], [], 0, f"New-file diff for {rel_posix} must only contain '+' lines"
                new_lines.extend(dl.text for dl in hunk.lines)
            output_text = _render_lines(new_lines, "\n", ends_with_newline=True, was_empty=True)
            operations.append(("write", None, new_target, output_text, rel_posix))
            modified_paths.append(rel_posix)
            continue

        assert old_target is not None
        if not old_target.is_file():
            return [], [], 0, f"File not found: {old_target.relative_to(workdir_resolved).as_posix()}"

        _raw, orig_lines, newline, ends_with_newline = _read_raw_text_and_style(old_target)
        was_empty = len(orig_lines) == 0
        updated_lines, hunk_err = _apply_hunks_to_lines(orig_lines, fd.hunks, rel_posix)
        if hunk_err or updated_lines is None:
            return [], [], 0, hunk_err or f"Failed to apply hunks to {rel_posix}"

        if fd.status == "deleted":
            if updated_lines:
                return [], [], 0, f"Deleted diff for {rel_posix} left unexpected remaining lines"
            operations.append(("delete", old_target, None, "", rel_posix))
            modified_paths.append(rel_posix)
        elif fd.status == "renamed":
            assert new_target is not None
            output_text = _render_lines(
                updated_lines, newline, ends_with_newline=ends_with_newline, was_empty=was_empty
            )
            operations.append(("rename", old_target, new_target, output_text, rel_posix))
            modified_paths.append(rel_posix)
        else:
            assert new_target is not None
            output_text = _render_lines(
                updated_lines, newline, ends_with_newline=ends_with_newline, was_empty=was_empty
            )
            operations.append(("write", old_target, new_target, output_text, rel_posix))
            modified_paths.append(rel_posix)

    return operations, modified_paths, total_hunks, None


def _sync_apply_unified_diff(
    workdir_resolved: Path,
    resolved_items: list[tuple[FileDiff, Path | None, Path | None]],
) -> dict[str, Any]:
    operations, modified_paths, total_hunks, plan_err = _plan_diff_operations(workdir_resolved, resolved_items)
    if plan_err:
        return {"ok": False, "error": plan_err}

    for op_kind, old_target, new_target, output_text, rel_posix in operations:
        if op_kind == "delete":
            assert old_target is not None
            old_target.unlink()
        elif op_kind == "write":
            assert new_target is not None
            new_target.parent.mkdir(parents=True, exist_ok=True)
            reverified = safe_workspace_path(workdir_resolved, rel_posix)
            if reverified != new_target:
                raise SecurityViolationError(f"Parent directory resolution changed unexpectedly for {rel_posix!r}")
            _atomic_write_text(new_target, output_text)
        elif op_kind == "rename":
            assert old_target is not None and new_target is not None
            new_target.parent.mkdir(parents=True, exist_ok=True)
            reverified = safe_workspace_path(workdir_resolved, rel_posix)
            if reverified != new_target:
                raise SecurityViolationError(f"Parent directory resolution changed unexpectedly for {rel_posix!r}")
            _atomic_write_text(new_target, output_text)
            if old_target != new_target and old_target.exists():
                old_target.unlink()

    return {
        "ok": True,
        "files_modified": modified_paths,
        "hunks_applied": total_hunks,
    }


async def apply_unified_diff(
    workdir: Path,
    diff_text: str,
    *,
    readonly_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Strictly validate and atomically apply a multi-file unified diff inside workdir."""
    if not isinstance(diff_text, str) or not diff_text.strip():
        return {"ok": False, "error": "Diff text cannot be empty"}

    file_diffs = parse_diff(diff_text)
    if not file_diffs:
        return {"ok": False, "error": "No valid unified diff entries found"}

    def _prepare() -> tuple[Path, list[tuple[FileDiff, Path | None, Path | None]], str | None]:
        workdir_resolved = Path(workdir).resolve()
        items, err = _resolve_diff_targets(workdir_resolved, file_diffs, readonly_paths=readonly_paths)
        return workdir_resolved, items, err

    workdir_resolved, resolved_items, resolve_err = await asyncio.to_thread(_prepare)
    if resolve_err:
        return {"ok": False, "error": resolve_err}

    unique_locks: dict[str, Path] = {}
    for _fd, old_target, new_target in resolved_items:
        for candidate in (old_target, new_target):
            if candidate is not None:
                unique_locks.setdefault(_norm_lock_key(candidate), candidate)

    sorted_lock_paths = [unique_locks[k] for k in sorted(unique_locks)]
    async with contextlib.AsyncExitStack() as stack:
        for lock_path in sorted_lock_paths:
            await stack.enter_async_context(_get_path_lock(lock_path))
        return await asyncio.to_thread(_sync_apply_unified_diff, workdir_resolved, resolved_items)


__all__ = [
    "_get_path_lock",
    "apply_unified_diff",
    "create_file",
    "edit_hashlines",
    "list_files",
    "read_hashlines",
    "search_grep",
]
