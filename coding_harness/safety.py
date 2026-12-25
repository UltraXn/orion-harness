from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import math
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


class SecurityViolationError(ValueError):
    """Raised when a coding harness operation violates a security boundary."""


def require_level_zero(permission_level: int) -> None:
    """Fail closed unless permission_level is strictly integer 0 (booleans rejected)."""
    if isinstance(permission_level, bool) or not isinstance(permission_level, int) or permission_level != 0:
        raise SecurityViolationError(
            f"Coding harness operations require permission_level == 0 (got {permission_level!r})"
        )


PROTECTED_PATH_PARTS: frozenset[str] = frozenset(
    {
        ".git",
        "credentials",
        "secrets",
        "orion-bridge",
    }
)

PROTECTED_FILE_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "*.pem",
    "*.key",
    "*.crt",
    "*.p8",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite",
    "*.sqlite3",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
)

TEST_CONFIG_FILENAMES: tuple[str, ...] = (
    "conftest.py",
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
)

SHADOW_BLOCKED_FILENAMES: tuple[str, ...] = (
    "sitecustomize.py",
    "usercustomize.py",
    "pytest.py",
    "hypothesis.py",
)


def is_readonly_or_config_path(
    rel_path: str | Path,
    *,
    readonly_paths: Sequence[str] | None = None,
) -> bool:
    """Check if rel_path is in readonly_paths or is a protected test config / shadow import file."""
    p = Path(rel_path)
    filename = p.name.lower().rstrip(" .")
    if filename in TEST_CONFIG_FILENAMES or filename in SHADOW_BLOCKED_FILENAMES:
        return True
    if readonly_paths:
        norm_posix = p.as_posix().lower().lstrip("./")
        for ro in readonly_paths:
            ro_norm = Path(ro).as_posix().lower().lstrip("./")
            if norm_posix == ro_norm or norm_posix.startswith(ro_norm.rstrip("/") + "/"):
                return True
    return False


def validate_writable_path(
    workdir: str | Path,
    rel_path: str | Path,
    *,
    readonly_paths: Sequence[str] | None = None,
) -> Path:
    """Validate target path is safe to write, rejecting protected, readonly and test config paths."""
    resolved = safe_workspace_path(workdir, rel_path)
    workdir_resolved = Path(workdir).resolve()
    rel_resolved = resolved.relative_to(workdir_resolved)
    if is_readonly_or_config_path(rel_resolved, readonly_paths=readonly_paths):
        raise SecurityViolationError(
            f"Modification of protected or readonly path is forbidden: {rel_resolved.as_posix()!r}"
        )
    return resolved


def _normalize_part_for_protection(part: str) -> str:
    if part in (".", ".."):
        return part
    return part.lower().rstrip(" .")


def is_protected_path(rel_path: Path) -> bool:
    """Return True if any component of rel_path matches protected dirs or secret file globs."""
    for part in rel_path.parts:
        if not part or part in (".", ".."):
            continue
        norm = _normalize_part_for_protection(part)
        if norm in PROTECTED_PATH_PARTS:
            return True
        if any(fnmatch.fnmatchcase(norm, pattern) for pattern in PROTECTED_FILE_GLOBS):
            return True
    return False


def _validate_intermediate_components(
    base: Path,
    parts: Sequence[str],
    root_resolved: Path,
    *,
    allow_protected: bool,
) -> None:
    cur = base
    for part in parts:
        if not part or part == ".":
            continue
        if not allow_protected and part != "..":
            norm = _normalize_part_for_protection(part)
            if norm in PROTECTED_PATH_PARTS or any(
                fnmatch.fnmatchcase(norm, pattern) for pattern in PROTECTED_FILE_GLOBS
            ):
                raise SecurityViolationError(f"Access to protected path component {part!r} is forbidden")
        cur = cur / part
        if cur.is_symlink():
            try:
                link_resolved = cur.resolve()
            except (OSError, RuntimeError) as exc:
                raise SecurityViolationError(f"Unable to resolve symlink component {cur}: {exc}") from exc
            if not link_resolved.is_relative_to(root_resolved):
                raise SecurityViolationError(f"Symlink component {cur} escapes workspace root {root_resolved}")
            if not allow_protected and is_protected_path(link_resolved.relative_to(root_resolved)):
                raise SecurityViolationError(f"Symlink target {link_resolved} points to a protected path")
        elif part == "..":
            try:
                step_resolved = cur.resolve()
            except (OSError, RuntimeError) as exc:
                raise SecurityViolationError(f"Unable to resolve traversal step {cur}: {exc}") from exc
            if not step_resolved.is_relative_to(root_resolved):
                raise SecurityViolationError(f"Path traversal via '..' escapes workspace root {root_resolved}")


def _normalize_parts_no_collapse(path: Path) -> tuple[str, ...]:
    parts: list[str] = []
    for idx, part in enumerate(path.parts):
        if part == ".":
            continue
        norm = os.path.normcase(part) if os.name == "nt" else part
        if idx == 0 and os.name == "nt" and path.drive:
            norm = norm.rstrip("\\/") + "\\"
        parts.append(norm)
    return tuple(parts)


def _extract_abs_relative_parts(target_path: Path, root_raw: Path, root_resolved: Path) -> tuple[str, ...] | None:
    target_norm = _normalize_parts_no_collapse(target_path)
    raw_abs = Path(os.path.abspath(root_raw))
    for prefix_path in (root_resolved, raw_abs):
        prefix_norm = _normalize_parts_no_collapse(prefix_path)
        if len(target_norm) >= len(prefix_norm) and target_norm[: len(prefix_norm)] == prefix_norm:
            return target_norm[len(prefix_norm) :]
    return None


def safe_workspace_path(root: str | Path, target: str | Path, *, allow_protected: bool = False) -> Path:
    """Resolve target strictly inside root and reject symlinks, ADS colons, or protected paths."""
    if not root or (isinstance(root, str) and not root.strip()):
        raise SecurityViolationError("Workspace root cannot be empty")
    if "\x00" in str(root):
        raise SecurityViolationError("Workspace root contains NUL byte")
    if not isinstance(target, str | Path):
        raise SecurityViolationError(f"Target path must be str or Path (got {type(target).__name__})")

    target_str = str(target)
    if not target_str or not target_str.strip():
        raise SecurityViolationError("Target path cannot be empty")
    if "\x00" in target_str:
        raise SecurityViolationError("Target path contains NUL byte")

    try:
        root_raw = Path(root)
        root_resolved = root_raw.resolve()
        target_path = Path(target_str)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SecurityViolationError(f"Invalid path input: {exc}") from exc

    if target_path.drive and not target_path.root:
        raise SecurityViolationError(f"Drive-relative path {target_str!r} is not permitted")

    colon_start = 1 if (target_path.drive or target_path.anchor) else 0
    for part in target_path.parts[colon_start:]:
        if ":" in part:
            raise SecurityViolationError(f"NTFS alternate data stream or ':' in path component {part!r} is forbidden")

    if target_path.is_absolute() or bool(target_path.root):
        rel_parts = _extract_abs_relative_parts(target_path, root_raw, root_resolved)
        if rel_parts is None:
            raise SecurityViolationError(
                f"Absolute target path {target_str!r} does not start inside workspace root {root_resolved}"
            )
        _validate_intermediate_components(root_resolved, rel_parts, root_resolved, allow_protected=allow_protected)
        try:
            resolved = target_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise SecurityViolationError(f"Cannot resolve target path {target_str!r}: {exc}") from exc

        if not resolved.is_relative_to(root_resolved):
            raise SecurityViolationError(f"Target path {resolved} is outside workspace root {root_resolved}")
    else:
        _validate_intermediate_components(
            root_resolved, target_path.parts, root_resolved, allow_protected=allow_protected
        )
        try:
            resolved = (root_resolved / target_path).resolve()
        except (OSError, RuntimeError) as exc:
            raise SecurityViolationError(f"Cannot resolve target path {target_str!r}: {exc}") from exc

        if not resolved.is_relative_to(root_resolved):
            raise SecurityViolationError(f"Target path {resolved} is outside workspace root {root_resolved}")

    rel_resolved = resolved.relative_to(root_resolved)
    if not allow_protected and is_protected_path(rel_resolved):
        raise SecurityViolationError(f"Access to protected workspace path {rel_resolved.as_posix()!r} is forbidden")

    return resolved


def _load_judgment_day_patterns() -> list[tuple[re.Pattern[str], str]]:
    try:
        from coding_harness.judgment_day import SECRET_PATTERNS

        return list(SECRET_PATTERNS)
    except Exception:
        return []


def _desc_to_label(desc: str) -> str:
    low = desc.lower()
    if "bearer" in low:
        return "bearer"
    if "github" in low:
        return "github_token"
    if "anthropic" in low:
        return "anthropic_key"
    if "openai" in low:
        return "openai_key"
    if "aws" in low:
        return "aws_key"
    if "google" in low:
        return "google_key"
    if "slack" in low:
        return "slack_token"
    if "discord" in low:
        return "discord_token"
    if "llave privada" in low or "private" in low or "ssh" in low:
        return "pem_private_key"
    return "secret"


_PEM_BLOCK_PATTERN = (
    re.compile(
        r"-----BEGIN\s+(?:[A-Z0-9 ]*\s+)?PRIVATE\s+KEY-----[\s\S]*?-----END\s+(?:[A-Z0-9 ]*\s+)?PRIVATE\s+KEY-----"
    ),
    "pem_private_key",
    False,
)

_PEM_HEADER_PATTERN = (
    re.compile(r"-----BEGIN\s+(?:[A-Z0-9 ]*\s+)?PRIVATE\s+KEY-----"),
    "pem_private_key",
    False,
)

_DB_URL_PATTERN = (
    re.compile(
        r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|mssql)://(?P<v>[^:\s/@]+:[^@\s]+)@"
    ),
    "db_credentials",
    True,
)

_EXTRA_SECRET_PATTERNS: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"(?P<v>sk-ant-[A-Za-z0-9_\-]{16,})"), "anthropic_key", True),
    (re.compile(r"(?P<v>sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,})"), "openai_key", True),
    (re.compile(r"(?P<v>\bAIza[0-9A-Za-z_\-]{35}\b)"), "google_key", True),
    (re.compile(r"(?P<v>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"), "aws_key", True),
    (
        re.compile(r"(?P<v>\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{30,})"),
        "github_token",
        True,
    ),
    (re.compile(r"(?P<v>\bxox[abposr]-[0-9A-Za-z\-]{16,})"), "slack_token", True),
    (
        re.compile(r"(?P<v>\b[A-Za-z0-9_\-]{23,28}\.[A-Za-z0-9_\-]{6}\.[A-Za-z0-9_\-]{27,})"),
        "discord_token",
        True,
    ),
    (re.compile(r"(?i)\bBearer\s+(?P<v>[A-Za-z0-9._\-+/=]{12,})"), "bearer", True),
    (
        re.compile(
            r"""\b[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|DSN|DATABASE_URL)\b\s*=\s*(?P<v>[^\s"'=\[\]]{12,})"""
        ),
        "env_secret",
        True,
    ),
]

_JD_SECRET_PATTERNS: list[tuple[re.Pattern[str], str, bool]] = [
    (pat, _desc_to_label(desc), "v" in pat.groupindex) for pat, desc in _load_judgment_day_patterns()
]

_ALL_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    _PEM_BLOCK_PATTERN,
    _PEM_HEADER_PATTERN,
    _DB_URL_PATTERN,
    *_EXTRA_SECRET_PATTERNS,
    *_JD_SECRET_PATTERNS,
)


def _replace_secret_match(match: re.Match[str], label: str, use_group_v: bool) -> str:
    replacement = f"[REDACTED:{label}]"
    if not use_group_v or "v" not in match.groupdict():
        return replacement
    full = match.group(0)
    start_full = match.start(0)
    start_v, end_v = match.span("v")
    rel_start = start_v - start_full
    rel_end = end_v - start_full
    return f"{full[:rel_start]}{replacement}{full[rel_end:]}"


def _apply_redaction_pattern(text: str, pattern: re.Pattern[str], label: str, use_group_v: bool) -> str:
    def _repl(match: re.Match[str]) -> str:
        return _replace_secret_match(match, label, use_group_v)

    return pattern.sub(_repl, text)


def redact_secrets(text: str) -> str:
    """Redact API keys, tokens, PEM blocks, Bearer headers, and DB credentials from text."""
    if not text:
        return text
    redacted = text
    for pattern, label, use_group_v in _ALL_REDACTION_PATTERNS:
        redacted = _apply_redaction_pattern(redacted, pattern, label, use_group_v)
    return redacted


SAFE_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "COMSPEC",
        "WINDIR",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "LANG",
        "LC_ALL",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "TERM",
        "NO_COLOR",
        "CI",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "SYSTEMDRIVE",
    }
)

_SENSITIVE_ENV_REGEX = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE|PRIVATE|DSN|DATABASE_URL|AUTH(?!OR)"
)


def scrub_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra_allow: Iterable[str] = (),
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a sanitized subprocess environment with strict allowlist + sensitive-name denylist."""
    source = os.environ if base_env is None else base_env
    extra_allow_upper = {name.upper() for name in extra_allow}
    cleaned: dict[str, str] = {}

    for raw_key, raw_val in source.items():
        key_upper = raw_key.upper()
        in_extra_allow = key_upper in extra_allow_upper
        in_safe_allow = key_upper in SAFE_ENV_ALLOWLIST

        if not in_safe_allow and not in_extra_allow:
            continue
        if not in_extra_allow and _SENSITIVE_ENV_REGEX.search(key_upper):
            continue

        out_key = raw_key if (raw_key in SAFE_ENV_ALLOWLIST or not in_safe_allow) else key_upper
        cleaned[out_key] = str(raw_val)

    if extra_env:
        for raw_key, raw_val in extra_env.items():
            cleaned[str(raw_key)] = str(raw_val)

    cleaned["PYTHONIOENCODING"] = "utf-8"
    cleaned["PYTHONUTF8"] = "1"
    return cleaned


ALLOWED_BINARIES: frozenset[str] = frozenset(
    {
        "python",
        "python3",
        "pytest",
        "ruff",
        "mypy",
        "git",
        "rg",
        "cargo",
        "rustc",
        "npm",
        "pnpm",
        "node",
        "tsc",
        "opencode",
        "pi",
        "claude",
    }
)

BLOCKED_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "push",
        "remote",
        "gc",
        "filter-branch",
        "filter-repo",
        "daemon",
        "credential",
        "submodule",
    }
)

_BLOCKED_GIT_GLOBAL_FLAGS: frozenset[str] = frozenset(
    {
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--exec-path",
        "--super-prefix",
        "--config-env",
    }
)

_BLOCKED_GIT_GLOBAL_PREFIXES: tuple[str, ...] = tuple(f"{flag}=" for flag in sorted(_BLOCKED_GIT_GLOBAL_FLAGS))

SAFE_GIT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "core.quotepath",
        "color.ui",
        "diff.algorithm",
        "user.name",
        "user.email",
        "advice.detachedhead",
    }
)

_GIT_CONFIG_READ_FLAGS: frozenset[str] = frozenset({"--get", "--get-all", "--get-regexp", "--list", "-l"})
_GIT_CONFIG_READ_SUBCOMMANDS: frozenset[str] = frozenset({"get", "list"})

# Model-requested commands (native `run_tests` tool) are limited to test and lint
# runners; the broader ALLOWED_BINARIES stays available to harness-internal calls.
AGENT_TEST_BINARIES: frozenset[str] = frozenset({"python", "python3", "pytest", "ruff", "mypy"})
_AGENT_PYTHON_MODULES: frozenset[str] = frozenset({"pytest", "ruff", "mypy", "py_compile"})

_FALLBACK_LETHAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"rm\s+(?:-[a-zA-Z0-9_-]+\s+)*(?:-[a-zA-Z]*[rf][a-zA-Z]*|--no-preserve-root)\s+(?:/(?:\s|$|\*)|~(?:\s|$|/|\*)|\*(?:\s|$))",
        re.IGNORECASE,
    ),
    re.compile(
        r"rm\s+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|\s+--no-preserve-root)\s+[/~*]",
        re.IGNORECASE,
    ),
    re.compile(
        r"rm\s+-rf\s+(/root/Vault|/root/data|/root/orionXn|/etc|/boot|/usr|/var|/dev|/sys|/proc)",
        re.IGNORECASE,
    ),
    re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE),
    re.compile(r"\bdd\s+.*of=/dev/", re.IGNORECASE),
    re.compile(r"\b(?:wipefs|fdisk|parted|fastboot|flash_erase)\b", re.IGNORECASE),
    re.compile(r">\s*/dev/(?:sd|nvme|mmcblk|block)", re.IGNORECASE),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"chmod\s+(?:-R\s+)?(?:000|777)\s+/", re.IGNORECASE),
    re.compile(r"chown\s+-R\s+.*\s+/", re.IGNORECASE),
    re.compile(r"\b(?:shutdown|reboot)\b", re.IGNORECASE),
    re.compile(r"\binit\s+[06]\b", re.IGNORECASE),
)


def _normalize_binary_stem(executable: str) -> str:
    name = Path(executable.strip().replace("\\", "/")).name.lower()
    for ext in (".exe", ".cmd", ".bat"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def _validate_python_argv(argv: Sequence[str], *, allow_python_inline: bool) -> None:
    if allow_python_inline:
        return
    idx = 1
    while idx < len(argv):
        arg = argv[idx]
        if arg in ("--", "-"):
            break
        if arg == "-m" or arg.startswith("-m"):
            break
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            idx += 2
            continue
        if arg.startswith(("-W", "-X")) and len(arg) > 2:
            idx += 1
            continue
        if arg.startswith("--"):
            idx += 1
            continue
        if arg.startswith("-") and len(arg) > 1:
            if "c" in arg[1:]:
                raise SecurityViolationError("Inline Python execution (-c) is forbidden by default")
            idx += 1
            continue
        break


_NODE_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-r",
        "--require",
        "--import",
        "--loader",
        "--experimental-loader",
        "--conditions",
        "-C",
        "--env-file",
        "--input-type",
        "--title",
        "--max-old-space-size",
        "--redirect-warnings",
        "--diagnostic-dir",
        "--heapsnapshot-signal",
    }
)


def _validate_node_argv(argv: Sequence[str]) -> None:
    idx = 1
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--":
            break
        if arg in ("--eval", "--print") or arg.startswith(("--eval=", "--print=")):
            raise SecurityViolationError("Inline Node.js execution (--eval/--print) is forbidden")
        if arg in _NODE_VALUE_FLAGS:
            idx += 2
            continue
        if arg.startswith("--"):
            idx += 1
            continue
        if arg.startswith("-") and len(arg) > 1:
            flags = arg[1:]
            if "e" in flags or "p" in flags:
                raise SecurityViolationError("Inline Node.js execution (-e/-p) is forbidden")
            idx += 1
            continue
        break


def _validate_git_config_kv(kv: str) -> None:
    if "=" not in kv:
        raise SecurityViolationError(f"Git -c override must be in key=value form (got {kv!r})")
    key, _, _val = kv.partition("=")
    norm_key = key.strip().lower()
    if norm_key not in SAFE_GIT_CONFIG_KEYS:
        raise SecurityViolationError(f"Blocked non-allowlisted git -c config key: {norm_key!r}")


def _validate_git_argv(argv: Sequence[str]) -> None:
    idx = 1
    subcmd: str | None = None
    subcmd_idx = -1

    while idx < len(argv):
        tok = argv[idx]
        if tok == "--":
            break
        if tok == "-C" or tok.startswith("-C"):
            raise SecurityViolationError(f"Blocked global git directory override flag: {tok!r}")
        if tok in _BLOCKED_GIT_GLOBAL_FLAGS or tok.startswith(_BLOCKED_GIT_GLOBAL_PREFIXES):
            raise SecurityViolationError(f"Blocked global git override flag: {tok!r}")
        if tok == "-c":
            if idx + 1 >= len(argv):
                raise SecurityViolationError("Incomplete git -c flag without key=value")
            _validate_git_config_kv(argv[idx + 1])
            idx += 2
            continue
        if tok.startswith("-c") and len(tok) > 2:
            _validate_git_config_kv(tok[2:])
            idx += 1
            continue
        if tok == "--list-cmds" or tok.startswith("--list-cmds="):
            idx += 2 if tok == "--list-cmds" else 1
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        subcmd = tok.lower()
        subcmd_idx = idx
        break

    if subcmd is None:
        return

    if subcmd in BLOCKED_GIT_SUBCOMMANDS or subcmd.startswith("credential"):
        raise SecurityViolationError(f"Blocked git subcommand: {subcmd!r}")

    rest = argv[subcmd_idx + 1 :]
    if subcmd == "reset":
        for arg in rest:
            if arg == "--":
                break
            if arg == "--hard" or arg.startswith("--hard="):
                raise SecurityViolationError("Blocked destructive git command: 'git reset --hard'")
    elif subcmd == "clean":
        has_force = False
        has_dir = False
        has_ignored = False
        for arg in rest:
            if arg == "--":
                break
            if arg == "--force":
                has_force = True
            elif arg.startswith("-") and not arg.startswith("--"):
                flags = arg[1:]
                if "f" in flags:
                    has_force = True
                if "d" in flags:
                    has_dir = True
                if "x" in flags or "X" in flags:
                    has_ignored = True
        if has_force or (int(has_force) + int(has_dir) + int(has_ignored) >= 2):
            raise SecurityViolationError("Blocked destructive git clean flags (-f/-x/-d)")
    elif subcmd == "config":
        opts = list(rest[: list(rest).index("--")]) if "--" in rest else list(rest)
        for arg in opts:
            if arg in ("--global", "--system") or arg.startswith(("--global=", "--system=")):
                raise SecurityViolationError(f"Blocked system/global git config modification: {arg!r}")
        # Linked worktrees share the main repository's config, so any write here
        # (core.fsmonitor, core.hooksPath, alias.*) would execute code outside the worktree.
        is_read = bool(opts) and (
            opts[0] in _GIT_CONFIG_READ_SUBCOMMANDS
            or any(arg in _GIT_CONFIG_READ_FLAGS or arg.startswith("--get") for arg in opts)
        )
        if not is_read:
            raise SecurityViolationError("Blocked git config write: only read-only git config forms are allowed")


def _is_lethal_command_text(cmd_text: str) -> bool:
    for pattern in _FALLBACK_LETHAL_PATTERNS:
        if pattern.search(cmd_text):
            return True
    tools_mod = sys.modules.get("tools")
    if tools_mod is not None:
        checker = getattr(tools_mod, "is_command_lethal", None)
        if callable(checker) and checker(cmd_text):
            return True
    return False


def validate_shell_argv(
    argv: Sequence[str],
    *,
    allowed_binaries: frozenset[str] | None = None,
    allow_python_inline: bool = False,
) -> list[str]:
    """Validate an argv sequence against binary allowlist, git subcommand rules, and lethal patterns."""
    if isinstance(argv, str | bytes | bytearray) or not isinstance(argv, Sequence):
        raise SecurityViolationError("Command argv must be a sequence of strings, not a shell string")
    if len(argv) == 0:
        raise SecurityViolationError("Command argv cannot be empty")

    validated: list[str] = []
    for idx, item in enumerate(argv):
        if not isinstance(item, str):
            raise SecurityViolationError(f"Command argv[{idx}] must be str (got {type(item).__name__})")
        if "\x00" in item:
            raise SecurityViolationError(f"Command argv[{idx}] contains NUL byte")
        validated.append(item)

    if not validated[0].strip():
        raise SecurityViolationError("Command binary cannot be empty")

    stem = _normalize_binary_stem(validated[0])
    effective_allowed = ALLOWED_BINARIES if allowed_binaries is None else allowed_binaries
    if stem not in effective_allowed:
        raise SecurityViolationError(f"Binary {stem!r} is not in allowed binaries allowlist")

    if stem in ("python", "python3"):
        _validate_python_argv(validated, allow_python_inline=allow_python_inline)
    elif stem == "git":
        _validate_git_argv(validated)
    elif stem == "node":
        _validate_node_argv(validated)

    joined = " ".join(validated)
    if _is_lethal_command_text(joined):
        raise SecurityViolationError("Command blocked by lethal-command guardrail")

    return validated


def validate_agent_test_argv(argv: Sequence[str]) -> list[str]:
    """Validate a model-requested command: only pytest/ruff/mypy or `python -m <runner>`.

    Arbitrary scripts (`python evil.py`), package runners (npm, cargo), git, and
    nested agent CLIs are rejected, so the agent cannot run code of its choosing
    outside a test runner.
    """
    validated = validate_shell_argv(argv, allowed_binaries=AGENT_TEST_BINARIES)
    if _normalize_binary_stem(validated[0]) in ("python", "python3") and (
        len(validated) < 3 or validated[1] != "-m" or validated[2] not in _AGENT_PYTHON_MODULES
    ):
        allowed = ", ".join(sorted(_AGENT_PYTHON_MODULES))
        raise SecurityViolationError(f"Agent python commands must be `python -m <{allowed}>`")
    return validated


def truncate_head_tail(text: str, max_chars: int = 12000) -> tuple[str, bool]:
    """Truncate text keeping 40% head and 60% tail so final tracebacks remain intact."""
    if max_chars < 0:
        raise ValueError(f"max_chars must be >= 0 (got {max_chars})")
    total = len(text)
    if total <= max_chars:
        return text, False
    if max_chars == 0:
        return "", True

    approx_marker = f"\n... [truncated {total} chars] ...\n"
    budget = max_chars - len(approx_marker)
    if budget <= 0:
        minimal = "... [truncated] ..."
        if max_chars <= len(minimal):
            return text[:max_chars], True
        head_only = max(0, (max_chars - len(minimal)) // 2)
        tail_only = max_chars - len(minimal) - head_only
        tail_slice = text[-tail_only:] if tail_only > 0 else ""
        return f"{text[:head_only]}{minimal}{tail_slice}"[:max_chars], True

    head_len = int(budget * 0.4)
    tail_len = budget - head_len
    omitted = total - head_len - tail_len
    marker = f"\n... [truncated {omitted} chars] ...\n"

    # Tighten once if omitted digits are shorter than total digits
    if len(marker) < len(approx_marker):
        new_budget = max_chars - len(marker)
        new_head = int(new_budget * 0.4)
        new_tail = new_budget - new_head
        new_omitted = total - new_head - new_tail
        candidate_marker = f"\n... [truncated {new_omitted} chars] ...\n"
        if new_head + len(candidate_marker) + new_tail <= max_chars:
            head_len, tail_len, marker = new_head, new_tail, candidate_marker

    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    result = f"{head}{marker}{tail}"
    return result, True


async def _terminate_and_collect(
    proc: asyncio.subprocess.Process,
    comm_task: asyncio.Task[tuple[bytes, bytes]],
) -> tuple[bytes, bytes]:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()

    if not comm_task.done():
        try:
            return await asyncio.wait_for(asyncio.shield(comm_task), timeout=1.0)
        except Exception:
            comm_task.cancel()
            with contextlib.suppress(BaseException):
                await comm_task
            return b"", b""
    try:
        return await comm_task
    except Exception:
        return b"", b""


def _resolve_cwd(cwd: str | Path) -> Path:
    cwd_path = Path(cwd).resolve()
    if not cwd_path.exists() or not cwd_path.is_dir():
        raise FileNotFoundError(f"Working directory does not exist: {cwd_path}")
    return cwd_path


async def run_safe_subprocess(
    argv: Sequence[str],
    cwd: str | Path,
    *,
    timeout: float = 120.0,
    env_extra: Mapping[str, str] | None = None,
    env_allow: Iterable[str] = (),
    max_output_chars: int = 12000,
    validate: bool = True,
    allowed_binaries: frozenset[str] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> tuple[int, str, str, bool]:
    """Execute a validated subprocess without shell=True, redacting secrets and bounding output."""
    if isinstance(timeout, bool) or not isinstance(timeout, int | float):
        raise ValueError(f"timeout must be a positive finite number (got {timeout!r})")
    timeout_secs = float(timeout)
    if not math.isfinite(timeout_secs) or timeout_secs <= 0.0:
        raise ValueError(f"timeout must be > 0 and finite (got {timeout!r})")

    if validate:
        cmd = validate_shell_argv(argv, allowed_binaries=allowed_binaries)
    else:
        if isinstance(argv, str | bytes | bytearray) or not isinstance(argv, Sequence) or len(argv) == 0:
            raise SecurityViolationError("Command argv must be a non-empty sequence of strings")
        cmd = []
        for idx, item in enumerate(argv):
            if not isinstance(item, str) or "\x00" in item:
                raise SecurityViolationError(f"Invalid argv[{idx}]")
            cmd.append(item)
        if not cmd[0].strip():
            raise SecurityViolationError("Command binary cannot be empty")

    cwd_path = await asyncio.to_thread(_resolve_cwd, cwd)

    env = scrub_env(extra_allow=env_allow, extra_env=env_extra)

    if cancel_event is not None and cancel_event.is_set():
        return -1, "", "[aborted: cancel_event already set]", False

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd_path),
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    comm_task: asyncio.Task[tuple[bytes, bytes]] = asyncio.create_task(proc.communicate())
    cancel_task: asyncio.Task[bool] | None = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )

    cancelled_by_event = False
    terminated = False
    try:
        if cancel_task is None:
            try:
                stdout_b, stderr_b = await asyncio.wait_for(asyncio.shield(comm_task), timeout=timeout_secs)
            except asyncio.TimeoutError as exc:
                terminated = True
                await _terminate_and_collect(proc, comm_task)
                raise TimeoutError(f"Command {cmd[0]!r} timed out after {timeout_secs}s") from exc
        else:
            done, _ = await asyncio.wait(
                {comm_task, cancel_task},
                timeout=timeout_secs,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if comm_task in done:
                cancel_task.cancel()
                with contextlib.suppress(BaseException):
                    await cancel_task
                stdout_b, stderr_b = await comm_task
            elif cancel_task in done:
                cancelled_by_event = True
                terminated = True
                stdout_b, stderr_b = await _terminate_and_collect(proc, comm_task)
            else:
                cancel_task.cancel()
                with contextlib.suppress(BaseException):
                    await cancel_task
                terminated = True
                await _terminate_and_collect(proc, comm_task)
                raise TimeoutError(f"Command {cmd[0]!r} timed out after {timeout_secs}s")
    except BaseException:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            with contextlib.suppress(BaseException):
                await cancel_task
        if not terminated:
            await _terminate_and_collect(proc, comm_task)
        raise

    stdout_text = redact_secrets(stdout_b.decode("utf-8", errors="replace"))
    stderr_text = redact_secrets(stderr_b.decode("utf-8", errors="replace"))

    if cancelled_by_event:
        note = "[aborted: cancel_event set]"
        stderr_text = f"{stderr_text}\n{note}" if stderr_text else note

    stdout_out, out_trunc = truncate_head_tail(stdout_text, max_chars=max_output_chars)
    stderr_out, err_trunc = truncate_head_tail(stderr_text, max_chars=max_output_chars)

    rc = proc.returncode
    if cancelled_by_event:
        returncode = rc if (rc is not None and rc != 0) else -1
    else:
        returncode = rc if rc is not None else 0

    return returncode, stdout_out, stderr_out, (out_trunc or err_trunc)
