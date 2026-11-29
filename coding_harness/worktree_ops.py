from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coding_harness.safety import (
    SecurityViolationError,
    is_protected_path,
    redact_secrets,
    run_safe_subprocess,
    safe_workspace_path,
    scrub_env,
    truncate_head_tail,
    validate_writable_path,
)
from coding_harness._worktree_driver import GhostContributor, _ensure_worktrees_excluded
from coding_harness.review.diff import _header_path, _split_git_header, parse_diff
from coding_harness.review.runner import get_local_diff

logger = logging.getLogger("orionXn.coding_harness.worktree_ops")

_C_ESCAPES: dict[str, int] = {
    "a": 7,
    "b": 8,
    "t": 9,
    "n": 10,
    "v": 11,
    "f": 12,
    "r": 13,
    '"': 34,
    "\\": 92,
}
_SYMLINK_MODE_RE = re.compile(r"^(?:new file mode|old mode|new mode|deleted file mode)\s+120000\b", re.MULTILINE)
_GIT_WORKTREE_LOCK: asyncio.Lock | None = None


def _get_worktree_lock() -> asyncio.Lock:
    global _GIT_WORKTREE_LOCK
    if _GIT_WORKTREE_LOCK is None:
        _GIT_WORKTREE_LOCK = asyncio.Lock()
    return _GIT_WORKTREE_LOCK


@dataclass
class WorktreeSession:
    """Metadata for an isolated git worktree checkout."""

    repo_path: Path
    worktree_path: Path
    branch_name: str
    base_ref: str
    created: bool = True


def _validate_git_ref(ref: str, *, field_name: str = "base_ref") -> str:
    if not isinstance(ref, str) or not ref.strip():
        raise SecurityViolationError(f"{field_name} must be a non-empty string")
    if "\x00" in ref or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in ref):
        raise SecurityViolationError(f"{field_name} contains invalid whitespace or control characters: {ref!r}")
    if ref.startswith("-"):
        raise SecurityViolationError(f"{field_name} cannot start with '-' (option injection): {ref!r}")
    return ref


def _prepare_worktree_dirs(repo_path: str | Path, branch_name: str) -> tuple[Path, Path]:
    repo = Path(repo_path).resolve()
    if not (repo / ".git").exists():
        raise ValueError(f"Not a valid git repository: {repo_path}")
    _ensure_worktrees_excluded(repo)
    sanitized_branch = branch_name.replace("/", "_")
    worktree_dir = repo / ".worktrees" / sanitized_branch
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    return repo, worktree_dir


def _unquote_git_path(name: str) -> str:
    if not (len(name) >= 2 and name[0] == '"' and name[-1] == '"'):
        return name
    body, out, idx = name[1:-1], bytearray(), 0
    while idx < len(body):
        ch = body[idx]
        if ch == "\\" and idx + 1 < len(body):
            nxt = body[idx + 1]
            if nxt in "01234567":
                octal_match = re.match(r"[0-7]{1,3}", body[idx + 1 :])
                if octal_match is not None:
                    octal = octal_match.group()
                    out.append(int(octal, 8))
                    idx += 1 + len(octal)
                    continue
            out.append(_C_ESCAPES.get(nxt, ord(nxt)))
            idx += 2
            continue
        out.extend(ch.encode("utf-8"))
        idx += 1
    return out.decode("utf-8", errors="replace")


def _parse_porcelain_branch(header: str) -> str:
    if header.startswith("No commits yet on "):
        return header[len("No commits yet on ") :].strip()
    if header.startswith("Initial commit on "):
        return header[len("Initial commit on ") :].strip()
    if header == "HEAD (no branch)":
        return "HEAD"
    return header.split("...", 1)[0].split(" ", 1)[0].strip()


def _extract_porcelain_path(raw_path: str) -> str:
    if " -> " in raw_path:
        _, new_part = raw_path.split(" -> ", 1)
        path_str = _unquote_git_path(new_part.strip())
    else:
        path_str = _unquote_git_path(raw_path.strip())
    return path_str.replace("\\", "/")


def _write_temp_patch(content: str) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        suffix=".patch",
        prefix="orion_patch_",
        delete=False,
    ) as tf:
        tf.write(content)
        return Path(tf.name)


async def create_worktree(repo_path: str | Path, slug: str, *, base_ref: str = "HEAD") -> WorktreeSession:
    """Create an isolated git worktree under `<repo>/.worktrees/<branch>` using async subprocesses."""
    if not isinstance(slug, str) or not slug.strip() or "\x00" in slug:
        raise ValueError("slug must be a non-empty string without NUL bytes")
    validated_ref = _validate_git_ref(base_ref, field_name="base_ref")

    branch_name = GhostContributor().generate_fix_branch_name(slug)
    repo, worktree_dir = await asyncio.to_thread(_prepare_worktree_dirs, repo_path, branch_name)

    async with _get_worktree_lock():
        proc = await asyncio.create_subprocess_exec(
            "git",
            "worktree",
            "add",
            "-b",
            branch_name,
            str(worktree_dir),
            validated_ref,
            cwd=str(repo),
            env=scrub_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=30.0)
        except asyncio.TimeoutError as exc:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise TimeoutError(f"git worktree add timed out after 30s for branch {branch_name!r}") from exc

    stdout_text = stdout_b.decode("utf-8", errors="replace").strip()
    stderr_text = stderr_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        err_detail = redact_secrets(stderr_text or stdout_text or f"exit code {proc.returncode}")
        raise RuntimeError(f"Failed to create git worktree: {err_detail}")

    return WorktreeSession(
        repo_path=repo,
        worktree_path=worktree_dir,
        branch_name=branch_name,
        base_ref=validated_ref,
        created=True,
    )


async def cleanup_worktree(session: WorktreeSession, *, delete_branch: bool = False) -> bool:
    """Remove an isolated git worktree, prune metadata, and optionally delete its branch."""
    repo = await asyncio.to_thread(session.repo_path.resolve)
    wt = await asyncio.to_thread(session.worktree_path.resolve)

    if wt == repo or repo.is_relative_to(wt):
        raise SecurityViolationError(f"Refusing to delete worktree path {wt} that equals or encloses repo_path {repo}")

    has_git = await asyncio.to_thread((repo / ".git").exists)
    if has_git:
        try:
            await run_safe_subprocess(
                ["git", "worktree", "remove", "--force", str(wt)],
                cwd=repo,
                timeout=30.0,
            )
        except Exception as exc:
            logger.warning("git worktree remove failed for %s: %s", wt, exc)

    if await asyncio.to_thread(wt.exists):
        await asyncio.to_thread(shutil.rmtree, wt, True)

    if has_git:
        try:
            await run_safe_subprocess(["git", "worktree", "prune"], cwd=repo, timeout=30.0)
        except Exception as exc:
            logger.warning("git worktree prune failed for %s: %s", repo, exc)

        if delete_branch and session.branch_name:
            branch = _validate_git_ref(session.branch_name, field_name="branch_name")
            try:
                await run_safe_subprocess(["git", "branch", "-D", branch], cwd=repo, timeout=30.0)
            except Exception as exc:
                logger.warning("git branch -D %s failed: %s", branch, exc)

    return not await asyncio.to_thread(wt.exists)


@asynccontextmanager
async def async_isolated_worktree(
    repo_path: str | Path,
    slug: str,
    *,
    base_ref: str = "HEAD",
    keep_on_success: bool = True,
    delete_branch_on_error: bool = True,
    delete_branch_on_cleanup: bool = False,
) -> AsyncIterator[WorktreeSession]:
    """Async context manager that creates an isolated git worktree and cleans up on error or policy."""
    session = await create_worktree(repo_path, slug, base_ref=base_ref)
    try:
        yield session
    except BaseException:
        await cleanup_worktree(session, delete_branch=delete_branch_on_error)
        raise
    if not keep_on_success:
        await cleanup_worktree(session, delete_branch=delete_branch_on_cleanup)


async def get_status(workdir: Path) -> dict[str, Any]:
    """Parse `git status --porcelain=v1 -b -uall` into structured file lists and cleanliness flag."""
    rc, out, err, _ = await run_safe_subprocess(
        ["git", "-c", "core.quotepath=false", "status", "--porcelain=v1", "-b", "-uall"],
        cwd=workdir,
    )
    if rc != 0:
        raise RuntimeError(f"git status failed: {(err or out).strip() or f'exit code {rc}'}")

    branch = "HEAD"
    staged: list[str] = []
    modified: list[str] = []
    untracked: list[str] = []
    deleted: list[str] = []

    for raw_line in out.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if line.startswith("## "):
            branch = _parse_porcelain_branch(line[3:].strip())
            continue
        if len(line) < 4:
            continue

        x = line[0]
        y = line[1]
        rel_path = _extract_porcelain_path(line[3:])

        if x == "?" and y == "?":
            untracked.append(rel_path)
            continue
        if x == "!" and y == "!":
            continue

        if x not in (" ", "?"):
            staged.append(rel_path)
        if y in ("M", "T", "U") or x == "U":
            modified.append(rel_path)
        if x == "D" or y == "D":
            deleted.append(rel_path)

    clean = not (staged or modified or untracked or deleted)
    return {
        "branch": branch,
        "staged": staged,
        "modified": modified,
        "untracked": untracked,
        "deleted": deleted,
        "clean": clean,
    }


async def get_changed_files(workdir: Path, *, include_protected: bool = False) -> list[str]:
    """Return sorted deduplicated POSIX relative paths of staged, modified, untracked, and deleted files.

    Deletions are included so `commit_changes` stages them and the commit matches the verified tree.
    """
    status = await get_status(workdir)
    candidates = set(status["staged"]) | set(status["modified"]) | set(status["untracked"]) | set(status["deleted"])
    visible: list[str] = []
    for rel in candidates:
        posix_rel = Path(rel).as_posix()
        if not include_protected and is_protected_path(Path(posix_rel)):
            continue
        visible.append(posix_rel)
    return sorted(set(visible))


async def get_diff(
    workdir: Path,
    *,
    base_ref: str | None = None,
    max_chars: int = 24000,
) -> tuple[str, bool]:
    """Return secret-redacted, head/tail-truncated local diff (including untracked files)."""
    validated_base: str | None = None
    if base_ref is not None:
        validated_base = _validate_git_ref(base_ref, field_name="base_ref")

    workdir_path = Path(workdir)
    try:
        raw_diff = await asyncio.to_thread(get_local_diff, base=validated_base, repo_root=workdir_path)
    except Exception as exc:
        logger.warning("get_local_diff failed, falling back to git diff: %s", exc)
        argv = ["git", "diff", f"{validated_base}...HEAD"] if validated_base else ["git", "diff"]
        rc, out, _err, _ = await run_safe_subprocess(argv, cwd=workdir_path, max_output_chars=max(max_chars * 2, 48000))
        raw_diff = out if rc == 0 else ""

    redacted = redact_secrets(raw_diff)
    return truncate_head_tail(redacted, max_chars=max_chars)


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _scan_raw_patch_header_paths(patch_text: str) -> list[str]:
    """Defense-in-depth scan of raw patch header lines (outside hunk bodies)."""
    header_paths: list[str] = []
    old_left = 0
    new_left = 0

    for raw_line in patch_text.splitlines():
        line = raw_line.rstrip("\r")
        if old_left > 0 or new_left > 0:
            kind = line[:1]
            if kind == "\\":
                continue
            if kind == " " or line == "":
                old_left -= 1
                new_left -= 1
                continue
            if kind == "-":
                old_left -= 1
                continue
            if kind == "+":
                new_left -= 1
                continue
            old_left = 0
            new_left = 0

        if line.startswith("diff --git "):
            rest = line[len("diff --git ") :]
            old_p, new_p = _split_git_header(rest)
            for candidate in (old_p, new_p):
                if candidate is not None:
                    header_paths.append(candidate)
        elif line.startswith(("--- ", "+++ ")):
            candidate = _header_path(line[4:].split("\t", 1)[0])
            if candidate is not None:
                header_paths.append(candidate)
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            header_paths.append(_unquote_git_path(line.split(" ", 2)[2]))
        elif (m := _HUNK_HEADER_RE.match(line)) is not None:
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1

    return header_paths


def _extract_patch_paths(patch_text: str) -> list[str]:
    if _SYMLINK_MODE_RE.search(patch_text):
        raise SecurityViolationError("Patches creating or modifying symlinks (mode 120000) are forbidden")

    raw_paths: list[str] = _scan_raw_patch_header_paths(patch_text)

    file_diffs = parse_diff(patch_text)
    if not file_diffs and not raw_paths:
        raise ValueError("Patch contains no recognizable file diffs")

    for fd in file_diffs:
        if fd.is_binary:
            raise SecurityViolationError("Binary git patches are not permitted")
        if fd.old_path is not None:
            raw_paths.append(fd.old_path)
        if fd.new_path is not None:
            raw_paths.append(fd.new_path)
        if fd.old_path is None and fd.new_path is None:
            raise ValueError("Patch entry has neither old_path nor new_path")

    if not raw_paths:
        raise ValueError("Patch contains no target file paths")
    return raw_paths


async def apply_patch(
    workdir: Path,
    patch_text: str,
    *,
    readonly_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Validate all touched patch paths against workspace boundaries, check, and apply unified diff."""
    if not isinstance(patch_text, str) or not patch_text.strip():
        raise ValueError("Patch text cannot be empty")

    workdir_resolved = await asyncio.to_thread(Path(workdir).resolve)
    raw_paths = _extract_patch_paths(patch_text)

    validated_rel: list[str] = []
    seen: set[str] = set()
    for p in raw_paths:
        resolved = validate_writable_path(workdir_resolved, p, readonly_paths=readonly_paths)
        if resolved == workdir_resolved:
            raise SecurityViolationError("Patch path cannot target workspace root '.'")
        rel_posix = resolved.relative_to(workdir_resolved).as_posix()
        if rel_posix not in seen:
            seen.add(rel_posix)
            validated_rel.append(rel_posix)

    tmp_path = await asyncio.to_thread(_write_temp_patch, patch_text)
    try:
        rc_check, out_check, err_check, _ = await run_safe_subprocess(
            ["git", "apply", "--check", str(tmp_path)],
            cwd=workdir_resolved,
        )
        if rc_check != 0:
            return {
                "ok": False,
                "error": f"git apply --check failed: {(err_check or out_check).strip() or f'exit code {rc_check}'}",
                "applied_files": [],
            }

        rc_apply, out_apply, err_apply, _ = await run_safe_subprocess(
            ["git", "apply", str(tmp_path)],
            cwd=workdir_resolved,
        )
        if rc_apply != 0:
            return {
                "ok": False,
                "error": f"git apply failed: {(err_apply or out_apply).strip() or f'exit code {rc_apply}'}",
                "applied_files": [],
            }

        return {"ok": True, "applied_files": sorted(validated_rel)}
    finally:
        with contextlib.suppress(OSError):
            await asyncio.to_thread(tmp_path.unlink, True)


async def commit_changes(
    workdir: Path,
    paths: Sequence[str],
    message: str,
    *,
    no_verify: bool = False,
) -> dict[str, Any]:
    """Validate explicit file paths, stage them safely (never -A or .), and create a git commit."""
    if isinstance(paths, str | bytes | bytearray) or not isinstance(paths, Sequence) or len(paths) == 0:
        raise ValueError("paths must be a non-empty sequence of relative file paths")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Commit message cannot be empty")

    workdir_resolved = await asyncio.to_thread(Path(workdir).resolve)
    rel_paths: list[str] = []
    seen: set[str] = set()
    for path_item in paths:
        resolved = safe_workspace_path(workdir_resolved, path_item)
        if resolved == workdir_resolved or await asyncio.to_thread(resolved.is_dir):
            raise SecurityViolationError(
                f"Refusing to stage workspace root or directory {path_item!r} in commit_changes"
            )
        rel_posix = resolved.relative_to(workdir_resolved).as_posix()
        if rel_posix not in seen:
            seen.add(rel_posix)
            rel_paths.append(rel_posix)

    rc_add, out_add, err_add, _ = await run_safe_subprocess(
        ["git", "add", "--", *rel_paths],
        cwd=workdir_resolved,
    )
    if rc_add != 0:
        return {"ok": False, "error": f"git add failed: {(err_add or out_add).strip() or f'exit code {rc_add}'}"}

    commit_argv = ["git", "commit", *(["--no-verify"] if no_verify else []), "-m", message]
    rc_commit, out_commit, err_commit, _ = await run_safe_subprocess(commit_argv, cwd=workdir_resolved)
    if rc_commit != 0:
        return {
            "ok": False,
            "error": f"git commit failed: {(err_commit or out_commit).strip() or f'exit code {rc_commit}'}",
        }

    rc_sha, out_sha, err_sha, _ = await run_safe_subprocess(["git", "rev-parse", "HEAD"], cwd=workdir_resolved)
    if rc_sha != 0:
        return {
            "ok": False,
            "error": f"git rev-parse HEAD failed: {(err_sha or out_sha).strip() or f'exit code {rc_sha}'}",
        }

    return {
        "ok": True,
        "commit_sha": out_sha.strip(),
        "committed_files": rel_paths,
    }


async def run_worktree_cmd(
    workdir: Path,
    argv: Sequence[str],
    *,
    timeout: float = 120.0,
    max_output_chars: int = 12000,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Execute a validated command inside workdir via run_safe_subprocess."""
    rc, out, err, trunc = await run_safe_subprocess(
        argv,
        cwd=workdir,
        timeout=timeout,
        max_output_chars=max_output_chars,
        cancel_event=cancel_event,
    )
    return {
        "ok": rc == 0,
        "returncode": rc,
        "stdout": out,
        "stderr": err,
        "truncated": trunc,
    }
