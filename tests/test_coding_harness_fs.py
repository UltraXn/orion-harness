from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from coding_harness import fs_tools
from coding_harness.fs_tools import (
    _get_path_lock,
    apply_unified_diff,
    create_file,
    edit_hashlines,
    list_files,
    read_hashlines,
    search_grep,
)
from coding_harness.safety import SecurityViolationError
from coding_harness.hashline import compute_line_hash


def _line_hash(line: str) -> str:
    return compute_line_hash(line)


async def test_read_hashlines_basic_range_and_empty_file(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_bytes(b"alpha\nbeta\ngamma\ndelta\n")

    res = await read_hashlines(tmp_path, "sample.py", start_line=2, max_lines=2)
    assert res["ok"] is True
    assert res["path"] == "sample.py"
    assert res["total_lines"] == 4
    assert res["start_line"] == 2
    assert res["end_line"] == 3
    assert res["content"] == (f"L2:{_line_hash('beta')} | beta\nL3:{_line_hash('gamma')} | gamma")

    beyond = await read_hashlines(tmp_path, "sample.py", start_line=10, max_lines=5)
    assert beyond["ok"] is True
    assert beyond["content"] == ""
    assert beyond["end_line"] == 0

    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    empty_res = await read_hashlines(tmp_path, "empty.txt")
    assert empty_res == {
        "ok": True,
        "path": "empty.txt",
        "total_lines": 0,
        "start_line": 1,
        "end_line": 0,
        "content": "",
    }


async def test_read_hashlines_errors_and_security(tmp_path: Path) -> None:
    missing = await read_hashlines(tmp_path, "missing.py")
    assert missing["ok"] is False

    bad_start = await read_hashlines(tmp_path, "missing.py", start_line=0)
    assert bad_start["ok"] is False

    bad_bool = await read_hashlines(tmp_path, "missing.py", max_lines=True)  # type: ignore[arg-type]
    assert bad_bool["ok"] is False

    (tmp_path / ".env").write_bytes(b"OPENAI_API_KEY=sk-proj-123456789012345678901234\n")
    with pytest.raises(SecurityViolationError):
        await read_hashlines(tmp_path, ".env")

    with pytest.raises(SecurityViolationError):
        await read_hashlines(tmp_path, "../outside.txt")


async def test_read_hashlines_redacts_secrets(tmp_path: Path) -> None:
    secret_file = tmp_path / "config_example.py"
    openai_tok = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1L2"
    db_url = "postgresql://admin:supersecretpass@db.internal:5432/prod"
    secret_file.write_bytes(f'KEY = "{openai_tok}"\nDB = "{db_url}"\n'.encode())

    res = await read_hashlines(tmp_path, "config_example.py")
    assert res["ok"] is True
    assert openai_tok not in res["content"]
    assert "supersecretpass" not in res["content"]
    assert "[REDACTED:" in res["content"]


async def test_edit_hashlines_preserves_crlf_and_no_trailing_newline(tmp_path: Path) -> None:
    crlf_file = tmp_path / "crlf.txt"
    crlf_file.write_bytes(b"one\r\ntwo\r\nthree\r\n")

    res = await edit_hashlines(
        tmp_path,
        "crlf.txt",
        [{"start_line": 2, "start_hash": _line_hash("two"), "new_content": "TWO"}],
    )
    assert res == {"ok": True, "path": "crlf.txt", "edits_applied": 1, "new_total_lines": 3}
    assert crlf_file.read_bytes() == b"one\r\nTWO\r\nthree\r\n"

    no_nl = tmp_path / "no_nl.txt"
    no_nl.write_bytes(b"first\r\nsecond")
    res2 = await edit_hashlines(
        tmp_path,
        "no_nl.txt",
        [{"start_line": 1, "start_hash": _line_hash("first"), "new_content": "FIRST"}],
    )
    assert res2["ok"] is True
    assert no_nl.read_bytes() == b"FIRST\r\nsecond"


async def test_edit_hashlines_empty_insert_and_eof_append(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.py"
    empty_file.write_bytes(b"")

    bad_empty = await edit_hashlines(
        tmp_path,
        "empty.py",
        [{"start_line": 1, "start_hash": "abc", "new_content": "x = 1"}],
    )
    assert bad_empty["ok"] is False
    assert empty_file.read_bytes() == b""

    ok_empty = await edit_hashlines(
        tmp_path,
        "empty.py",
        [{"start_line": 1, "start_hash": "", "new_content": "x = 1\ny = 2"}],
    )
    assert ok_empty == {"ok": True, "path": "empty.py", "edits_applied": 1, "new_total_lines": 2}
    assert empty_file.read_bytes() == b"x = 1\ny = 2\n"

    ok_eof = await edit_hashlines(
        tmp_path,
        "empty.py",
        [
            {"start_line": 1, "start_hash": _line_hash("x = 1"), "new_content": "x = 10"},
            {"start_line": 3, "start_hash": "", "end_line": 3, "new_content": "z = 3"},
        ],
    )
    assert ok_eof == {"ok": True, "path": "empty.py", "edits_applied": 2, "new_total_lines": 3}
    assert empty_file.read_bytes() == b"x = 10\ny = 2\nz = 3\n"


async def test_edit_hashlines_atomic_on_hash_mismatch_and_overlap(tmp_path: Path) -> None:
    target = tmp_path / "atomic.py"
    original = b"a = 1\nb = 2\nc = 3\n"
    target.write_bytes(original)

    mismatch = await edit_hashlines(
        tmp_path,
        "atomic.py",
        [
            {"start_line": 1, "start_hash": _line_hash("a = 1"), "new_content": "a = 99"},
            {"start_line": 2, "start_hash": "000", "new_content": "b = 99"},
        ],
    )
    assert mismatch["ok"] is False
    assert "Hash mismatch" in mismatch["error"]
    assert target.read_bytes() == original

    overlap = await edit_hashlines(
        tmp_path,
        "atomic.py",
        [
            {"start_line": 1, "start_hash": _line_hash("a = 1"), "end_line": 2, "new_content": "x"},
            {"start_line": 2, "start_hash": _line_hash("b = 2"), "new_content": "y"},
        ],
    )
    assert overlap["ok"] is False
    assert "Overlapping" in overlap["error"]
    assert target.read_bytes() == original


async def test_edit_hashlines_concurrent_serialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "shared.txt"
    target.write_bytes(b"v0\n")

    assert _get_path_lock(target.resolve()) is _get_path_lock(target.resolve())

    active = 0
    max_active = 0
    real_sync_edit = fs_tools._sync_edit_hashlines

    def tracked_sync_edit(workdir: Path, rel_path: str, edits: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            return real_sync_edit(workdir, rel_path, edits)
        finally:
            active -= 1

    monkeypatch.setattr(fs_tools, "_sync_edit_hashlines", tracked_sync_edit)

    results = await asyncio.gather(
        edit_hashlines(
            tmp_path, "shared.txt", [{"start_line": 1, "start_hash": _line_hash("v0"), "new_content": "v1"}]
        ),
        edit_hashlines(
            tmp_path, "shared.txt", [{"start_line": 1, "start_hash": _line_hash("v0"), "new_content": "v2"}]
        ),
    )
    assert max_active == 1
    ok_count = sum(1 for r in results if r["ok"])
    fail_count = sum(1 for r in results if not r["ok"])
    assert ok_count == 1
    assert fail_count == 1
    assert target.read_bytes() in (b"v1\n", b"v2\n")


async def test_create_file_overwrite_newlines_and_symlink_safety(tmp_path: Path) -> None:
    res = await create_file(tmp_path, "pkg/mod.py", "a = 1\r\nb = 2\n", newline="\r\n")
    assert res["ok"] is True
    assert res["path"] == "pkg/mod.py"
    assert (tmp_path / "pkg/mod.py").read_bytes() == b"a = 1\r\nb = 2\r\n"

    dup = await create_file(tmp_path, "pkg/mod.py", "new", overwrite=False)
    assert dup["ok"] is False

    over = await create_file(tmp_path, "pkg/mod.py", "line1\r\nline2\r\n", overwrite=True, newline="\n")
    assert over["ok"] is True
    assert (tmp_path / "pkg/mod.py").read_bytes() == b"line1\nline2\n"

    with pytest.raises(SecurityViolationError):
        await create_file(tmp_path, ".env.local", "SECRET=123")

    outside = tmp_path.parent / f"outside_{tmp_path.name}"
    outside.mkdir(exist_ok=True)
    escape_link = tmp_path / "escape_dir"
    try:
        escape_link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    with pytest.raises(SecurityViolationError):
        await create_file(tmp_path, "escape_dir/pwn.txt", "boom")


async def test_list_files_walk_and_git_hides_protected(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Docs\n", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (tmp_path / "private.key").write_text("key\n", encoding="utf-8")
    (tmp_path / "data.db").write_bytes(b"sqlite")
    (tmp_path / "credentials").mkdir()
    (tmp_path / "credentials" / "oauth.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("x\n", encoding="utf-8")

    walk_res = await list_files(tmp_path)
    assert walk_res["ok"] is True
    assert walk_res["files"] == ["README.md", "src/main.py"]
    assert walk_res["truncated"] is False

    py_only = await list_files(tmp_path, pattern="*.py")
    assert py_only["files"] == ["src/main.py"]

    capped = await list_files(tmp_path, max_results=1)
    assert capped["count"] == 1
    assert capped["truncated"] is True

    git_bin = shutil.which("git")
    if git_bin:
        await asyncio.to_thread(
            subprocess.run,
            [git_bin, "init"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
        (tmp_path / "ignored.txt").write_text("ignore me\n", encoding="utf-8")
        (tmp_path / "diseño_á.md").write_text("# Español\n", encoding="utf-8")
        git_res = await list_files(tmp_path)
        assert git_res["ok"] is True
        assert "ignored.txt" not in git_res["files"]
        assert ".env" not in git_res["files"]
        assert "private.key" not in git_res["files"]
        assert "src/main.py" in git_res["files"]
        assert "diseño_á.md" in git_res["files"]


async def test_search_grep_rg_and_python_fallback_redact_and_hide_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_secret = "sk-proj-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    (tmp_path / "app.py").write_text(
        f'def greet():\n    token = "{fake_secret}"\n    return "FIND_ME"\n',
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("find_me lowercase\nFIND_ME second\n", encoding="utf-8")
    (tmp_path / ".env").write_text("ENV_VAL=FIND_ME\n", encoding="utf-8")
    (tmp_path / "secret.key").write_text("KEY_VAL=FIND_ME\n", encoding="utf-8")

    empty_q = await search_grep(tmp_path, "")
    assert empty_q["ok"] is False

    bad_re = await search_grep(tmp_path, "[unclosed", regex=True)
    assert bad_re["ok"] is False

    # Test with native rg (if installed) and also force pure-Python fallback.
    for force_python in (False, True):
        if force_python:
            monkeypatch.setattr(shutil, "which", lambda _name: None)
        res = await search_grep(tmp_path, "FIND_ME", case_sensitive=True)
        assert res["ok"] is True
        paths = {m["path"] for m in res["matches"]}
        assert paths == {"app.py", "notes.txt"}
        assert ".env" not in paths
        assert "secret.key" not in paths

        sec = await search_grep(tmp_path, "sk-proj-", glob="*.py")
        assert sec["ok"] is True
        assert sec["count"] == 1
        assert "ABCDEFGHIJKLMNOPQRSTUVWXYZ" not in sec["matches"][0]["text"]
        assert "[REDACTED:" in sec["matches"][0]["text"]

        ci = await search_grep(tmp_path, r"find_me\s+\w+", regex=True, case_sensitive=False, max_matches=1)
        assert ci["ok"] is True
        assert ci["count"] == 1
        assert ci["truncated"] is True


async def test_apply_unified_diff_multifile_atomic_rollback_and_new_file(tmp_path: Path) -> None:
    f1 = tmp_path / "one.py"
    f2 = tmp_path / "two.py"
    f1_orig = b"def one():\r\n    return 1\r\n"
    f2_orig = b"def two():\n    return 2\n"
    f1.write_bytes(f1_orig)
    f2.write_bytes(f2_orig)

    bad_diff = """diff --git a/one.py b/one.py
--- a/one.py
+++ b/one.py
@@ -1,2 +1,2 @@
 def one():
-    return 1
+    return 10
diff --git a/two.py b/two.py
--- a/two.py
+++ b/two.py
@@ -1,2 +1,2 @@
 def two():
-    return 999
+    return 20
"""
    fail_res = await apply_unified_diff(tmp_path, bad_diff)
    assert fail_res["ok"] is False
    assert "mismatch" in fail_res["error"].lower()
    assert f1.read_bytes() == f1_orig
    assert f2.read_bytes() == f2_orig

    sec_diff = """diff --git a/one.py b/one.py
--- a/one.py
+++ b/one.py
@@ -1,2 +1,2 @@
 def one():
-    return 1
+    return 10
diff --git a/.env b/.env
--- /dev/null
+++ b/.env
@@ -0,0 +1 @@
+API_KEY=123
"""
    with pytest.raises(SecurityViolationError):
        await apply_unified_diff(tmp_path, sec_diff)
    assert f1.read_bytes() == f1_orig

    good_diff = """diff --git a/one.py b/one.py
--- a/one.py
+++ b/one.py
@@ -1,2 +1,2 @@
 def one():
-    return 1
+    return 10
diff --git a/sub/added.py b/sub/added.py
new file mode 100644
--- /dev/null
+++ b/sub/added.py
@@ -0,0 +1,2 @@
+def added():
+    return 3
"""
    ok_res = await apply_unified_diff(tmp_path, good_diff)
    assert ok_res["ok"] is True
    assert ok_res["files_modified"] == ["one.py", "sub/added.py"]
    assert ok_res["hunks_applied"] == 2
    assert f1.read_bytes() == b"def one():\r\n    return 10\r\n"
    assert (tmp_path / "sub" / "added.py").read_bytes() == b"def added():\n    return 3\n"

    empty_res = await apply_unified_diff(tmp_path, "   ")
    assert empty_res["ok"] is False


async def test_search_grep_propagates_subprocess_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "rg")

    async def fake_run_safe_subprocess(*_args: Any, **_kwargs: Any) -> tuple[int, str, str, bool]:
        return 0, "./a.py:1:matched line\n", "", True

    monkeypatch.setattr(fs_tools, "run_safe_subprocess", fake_run_safe_subprocess)

    res = await search_grep(tmp_path, "matched", max_matches=50)
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["truncated"] is True


async def test_apply_unified_diff_rejects_duplicate_targets(tmp_path: Path) -> None:
    target = tmp_path / "dup.py"
    orig = b"x = 1\ny = 2\n"
    target.write_bytes(orig)

    dup_diff = """diff --git a/dup.py b/dup.py
--- a/dup.py
+++ b/dup.py
@@ -1,2 +1,2 @@
-x = 1
+x = 10
 y = 2
diff --git a/dup.py b/dup.py
--- a/dup.py
+++ b/dup.py
@@ -1,2 +1,2 @@
 x = 1
-y = 2
+y = 20
"""
    res = await apply_unified_diff(tmp_path, dup_diff)
    assert res["ok"] is False
    assert "duplicate" in res["error"].lower()
    assert target.read_bytes() == orig
