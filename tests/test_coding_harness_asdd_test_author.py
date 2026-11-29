"""Unit tests for ASDD Stage 4 & 5a: Test Author, Acceptance Evals & RED Verification (Slice 7)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from coding_harness.asdd._llm import call_structured_llm
from coding_harness.asdd.models import SliceSpec, SpecDoc
from coding_harness.asdd.test_author import (
    _strip_code_and_think,
    _validate_authored_test_safety,
    apply_test_amendment_valve,
    generate_acceptance_evals,
    generate_slice_tests,
    strengthen_tests_for_survivors,
    verify_red_status,
)


@pytest.mark.asyncio
async def test_call_structured_llm_strips_think_blocks_and_closes_engine():
    """Verify <think> blocks are stripped before fence stripping/JSON parsing and engine closes."""
    mock_engine = MagicMock()
    mock_engine.chat_completion = AsyncMock(
        return_value={
            "choices": [
                {
                    "message": {
                        "content": '<think>internal chain of thought\n{"not": "this"}</think>\n```json\n{"status": "ok"}\n```'
                    }
                },
                {"message": {"content": '{"status": "wrong_choice"}'}},
            ]
        }
    )
    mock_engine.close = AsyncMock()

    with patch("coding_harness.asdd._llm.HybridInferenceEngine", return_value=mock_engine):
        res = await call_structured_llm(system_prompt="sys", user_prompt="usr")

    assert res == {"status": "ok"}
    mock_engine.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_call_structured_llm_coalesces_none_content_and_closes_on_error():
    """Verify None message content coalesces to empty string and engine closes even on failure."""
    mock_engine = MagicMock()
    mock_engine.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": None}}]})
    mock_engine.close = AsyncMock()

    with patch("coding_harness.asdd._llm.HybridInferenceEngine", return_value=mock_engine):
        res = await call_structured_llm(system_prompt="sys", user_prompt="usr")

    assert res == ""
    mock_engine.close.assert_awaited_once()

    failing_engine = MagicMock()
    failing_engine.chat_completion = AsyncMock(side_effect=RuntimeError("boom"))
    failing_engine.close = AsyncMock()

    with patch("coding_harness.asdd._llm.HybridInferenceEngine", return_value=failing_engine):
        with pytest.raises(RuntimeError, match="boom"):
            await call_structured_llm(system_prompt="sys", user_prompt="usr")

    failing_engine.close.assert_awaited_once()


def test_strip_code_and_think_removes_think_and_fences():
    """Verify _strip_code_and_think removes reasoning tags and markdown fences."""
    raw = "<think>\nreasoning\n</think>\n```python\ndef test_ok():\n    assert True\n```"
    assert _strip_code_and_think(raw) == "def test_ok():\n    assert True"
    assert _strip_code_and_think("```yaml\nkey: val\n```") == "key: val"
    assert _validate_authored_test_safety("   \n  ")[0] is False


@pytest.mark.parametrize(
    "unsafe_code",
    [
        "import os\ndef test_x():\n    os.system('whoami')\n",
        "import subprocess\ndef test_x():\n    subprocess.run(['ls'])\n",
        "import shutil\ndef test_x():\n    shutil.rmtree('/tmp/x')\n",
        "def test_x():\n    eval('1+1')\n",
        "def test_x():\n    exec('x = 1')\n",
        "import ctypes\ndef test_x():\n    assert ctypes is not None\n",
        "import socket\ndef test_x():\n    assert socket is not None\n",
        "import requests\ndef test_x():\n    requests.get('http://example.com')\n",
        "import httpx\ndef test_x():\n    httpx.get('http://example.com')\n",
        "import urllib.request\ndef test_x():\n    urllib.request.urlopen('http://example.com')\n",
        "import aiohttp\ndef test_x():\n    assert aiohttp is not None\n",
        "def test_broken(:\n    pass\n",
    ],
)
def test_validate_authored_test_safety_rejects_unsafe_or_invalid(unsafe_code: str):
    """Verify AST validator rejects dangerous imports/calls and syntax errors."""
    is_safe, reasons = _validate_authored_test_safety(unsafe_code)
    assert is_safe is False
    assert len(reasons) >= 1


def test_validate_authored_test_safety_allows_normal_tests():
    """Verify AST validator permits pytest, Hypothesis, pathlib, and unittest.mock."""
    safe_code = (
        "from pathlib import Path\n"
        "from unittest.mock import patch\n"
        "import pytest\n"
        "from hypothesis import given, strategies as st\n\n"
        "@given(st.integers())\n"
        "def test_prop(tmp_path: Path, n: int):\n"
        "    with patch('os.getenv', return_value='x'):\n"
        "        assert isinstance(n, int)\n"
    )
    is_safe, reasons = _validate_authored_test_safety(safe_code)
    assert is_safe is True
    assert reasons == []


def test_generate_acceptance_evals(tmp_path: Path):
    """Test generating acceptance eval tests from SpecDoc Gherkin scenarios with xfail bindings."""
    spec = SpecDoc(
        title="Payment Service",
        goals=["Process payments"],
        non_goals=[],
        glossary={"Stripe": "Payment gateway"},
        contracts=["Amount must be positive"],
        gherkin_scenarios=[
            "Scenario: Process valid card payment\n  Given card is valid\n  When amount is 100\n  Then payment succeeds"
        ],
        observability_signals=["payment_duration"],
        slices=[],
        raw_markdown="",
    )

    eval_path = generate_acceptance_evals(spec, output_dir=tmp_path / "tests" / "evals")
    assert eval_path.exists()
    assert eval_path.name == "eval_payment-service.py"
    content = eval_path.read_text(encoding="utf-8")
    assert "Process payments" in content
    assert "Amount must be positive" in content
    assert "def test_acceptance_specification_contracts():" in content
    assert '@pytest.mark.xfail(strict=False, reason="Pending post-merge acceptance binding")' in content
    assert 'pytest.fail("Acceptance scenario pending binding")' in content
    assert "assert True" not in content.split("def test_scenario_1():")[1]
    assert "\r" not in content


@pytest.mark.asyncio
async def test_generate_slice_tests(tmp_path: Path):
    """Test generating unit and Hypothesis tests for a slice via structured LLM."""
    slice_spec = SliceSpec(
        index=1,
        title="Token Bucket Limiter",
        goal="Implement rate limiter",
        files_to_create=["limiter.py"],
        files_to_modify=[],
        test_file="tests/test_limiter.py",
        estimated_loc=100,
    )
    spec = SpecDoc(
        title="Rate Limiter",
        goals=["Limit requests"],
        non_goals=[],
        glossary={},
        contracts=["Capacity cannot be negative"],
        gherkin_scenarios=[],
        observability_signals=[],
        slices=[slice_spec],
        raw_markdown="",
    )

    mock_llm_code = (
        "<think>Designing strict tests</think>\n"
        "```python\n"
        '"""Tests for token bucket limiter."""\n\n'
        "import pytest\n"
        "from hypothesis import given, strategies as st\n\n"
        "def test_limiter_initial_tokens():\n"
        "    from limiter import TokenBucket\n"
        "    bucket = TokenBucket(capacity=10)\n"
        "    assert bucket.tokens == 10\n"
        "```"
    )

    with patch("coding_harness.asdd.test_author.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {"test_code": mock_llm_code}

        test_path = await generate_slice_tests(slice_spec, spec, worktree=tmp_path)

    assert test_path.exists()
    assert test_path == tmp_path / "tests" / "test_limiter.py"
    content = test_path.read_text(encoding="utf-8")
    assert "TokenBucket" in content
    assert "<think>" not in content
    assert "\r" not in content


@pytest.mark.asyncio
async def test_generate_slice_tests_rejects_unsafe_code(tmp_path: Path):
    """Verify generate_slice_tests refuses to write unsafe AST test code."""
    slice_spec = SliceSpec(
        index=1,
        title="Unsafe Slice",
        goal="Reject unsafe code",
        files_to_create=["mod.py"],
        files_to_modify=[],
        test_file="tests/test_unsafe.py",
        estimated_loc=20,
    )
    spec = SpecDoc(
        title="Safety",
        goals=[],
        non_goals=[],
        glossary={},
        contracts=[],
        gherkin_scenarios=[],
        observability_signals=[],
        slices=[slice_spec],
        raw_markdown="",
    )

    with patch("coding_harness.asdd.test_author.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {
            "test_code": "import subprocess\ndef test_bad():\n    subprocess.run(['echo', 'hi'])\n"
        }

        with pytest.raises(ValueError, match="safety/AST validation"):
            await generate_slice_tests(slice_spec, spec, worktree=tmp_path)

    assert not (tmp_path / "tests" / "test_unsafe.py").exists()


@pytest.mark.asyncio
async def test_verify_red_status_valid_red(tmp_path: Path):
    """Test verify_red_status detects genuine RED test failure (missing module/class)."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_missing.py"
    test_file.write_text(
        "def test_unimplemented():\n    import non_existent_module\n    assert non_existent_module.run() is True\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_missing.py")
    assert is_red is True
    assert "ModuleNotFoundError" in output or "non_existent_module" in output


@pytest.mark.asyncio
async def test_verify_red_status_async_test_in_tmp_path(tmp_path: Path):
    """Verify async RED test works under --disable-socket with Windows Proactor loopback allowed."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_async_missing.py"
    test_file.write_text(
        "import pytest\n\n"
        "@pytest.mark.asyncio\n"
        "async def test_async_unimplemented():\n"
        "    import non_existent_async_mod\n"
        "    assert await non_existent_async_mod.fetch() is True\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_async_missing.py")
    assert is_red is True
    assert "ModuleNotFoundError" in output or "non_existent_async_mod" in output


@pytest.mark.asyncio
async def test_verify_red_status_syntax_error_not_valid_red(tmp_path: Path):
    """Test verify_red_status rejects syntax errors as invalid RED."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_broken_syntax.py"
    test_file.write_text(
        "def test_broken_syntax(:\n    pass\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_broken_syntax.py")
    assert is_red is False
    assert "Syntax error" in output


@pytest.mark.asyncio
async def test_verify_red_status_unexpected_pass(tmp_path: Path):
    """Test verify_red_status rejects tests that pass without implementation."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_trivial.py"
    test_file.write_text(
        "def test_always_passes():\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_trivial.py")
    assert is_red is False
    assert "unexpectedly passed" in output.lower()


@pytest.mark.asyncio
async def test_verify_red_status_rejects_name_error_in_test_file(tmp_path: Path):
    """Test verify_red_status rejects NameError originating in the test file."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_name_error.py"
    test_file.write_text(
        "def test_undefined_name():\n    assert undefined_helper() == 1\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_name_error.py")
    assert is_red is False
    assert "nameerror" in output.lower()


@pytest.mark.asyncio
async def test_verify_red_status_rejects_missing_fixture(tmp_path: Path):
    """Test verify_red_status rejects missing pytest fixtures."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_missing_fixture.py"
    test_file.write_text(
        "def test_needs_fixture(nonexistent_custom_fixture):\n    assert nonexistent_custom_fixture == 1\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_missing_fixture.py")
    assert is_red is False
    assert "fixture" in output.lower()


@pytest.mark.asyncio
async def test_verify_red_status_rejects_fixture_setup_error(tmp_path: Path):
    """Test verify_red_status rejects ERROR at setup fixture failures."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_setup_err.py"
    test_file.write_text(
        "import pytest\n\n"
        "@pytest.fixture\n"
        "def broken_fixture():\n"
        "    raise RuntimeError('fixture setup boom')\n\n"
        "def test_with_broken_fixture(broken_fixture):\n"
        "    assert False\n",
        encoding="utf-8",
    )

    is_red, output = await verify_red_status(tmp_path, "tests/test_setup_err.py")
    assert is_red is False
    assert "setup" in output.lower()


@pytest.mark.asyncio
async def test_verify_red_status_rejects_no_tests_collected(tmp_path: Path):
    """Test verify_red_status rejects returncode == 5 when no tests are collected."""
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_empty.py"
    test_file.write_text("# No test functions here\nVALUE = 1\n", encoding="utf-8")

    is_red, output = await verify_red_status(tmp_path, "tests/test_empty.py")
    assert is_red is False
    assert "no tests collected" in output.lower()


@pytest.mark.asyncio
async def test_apply_test_amendment_valve(tmp_path: Path):
    """Test applying a 1-attempt amendment valve to fix a test fixture error."""
    slice_spec = SliceSpec(
        index=0,
        title="Core Types",
        goal="Types",
        files_to_create=[],
        files_to_modify=[],
        test_file="tests/test_types.py",
        estimated_loc=50,
    )

    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_types.py"
    test_file.write_text(
        "import pytest\n"
        "@pytest.fixture\n"
        "def broken_fixture():\n"
        "    raise RuntimeError('fixture failed')\n"
        "def test_fn(broken_fixture):\n"
        "    assert True\n",
        encoding="utf-8",
    )

    fixed_code = (
        "import pytest\n"
        "@pytest.fixture\n"
        "def fixed_fixture():\n"
        "    return 42\n"
        "def test_fn(fixed_fixture):\n"
        "    from my_module import MyClass\n"
        "    assert MyClass().val == fixed_fixture\n"
    )

    with patch("coding_harness.asdd.test_author.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {
            "amended_test_code": fixed_code,
            "rationale": "Fixed runtime error in fixture and asserted on MyClass.",
        }

        success, decision = await apply_test_amendment_valve(
            worktree=tmp_path,
            slice_spec=slice_spec,
            error_trace="RuntimeError: fixture failed",
            run_id="run-amend-001",
        )

    assert success is True
    assert decision is not None
    assert decision.run_id == "run-amend-001"
    assert "fixture" in decision.rationale.lower()
    assert "MyClass" in test_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_apply_test_amendment_valve_rejects_unsafe_code(tmp_path: Path):
    """Verify amendment valve fails closed when LLM returns unsafe AST code."""
    slice_spec = SliceSpec(
        index=0,
        title="Core Types",
        goal="Types",
        files_to_create=[],
        files_to_modify=[],
        test_file="tests/test_types.py",
        estimated_loc=50,
    )
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_types.py"
    original = "def test_fn():\n    assert False\n"
    test_file.write_text(original, encoding="utf-8")

    with patch("coding_harness.asdd.test_author.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {
            "amended_test_code": "import os\ndef test_fn():\n    os.system('calc')\n",
            "rationale": "bad",
        }

        success, decision = await apply_test_amendment_valve(
            worktree=tmp_path,
            slice_spec=slice_spec,
            error_trace="NameError",
        )

    assert success is False
    assert decision is None
    assert test_file.read_text(encoding="utf-8") == original


@dataclass
class _DummyMutant:
    file_path: str
    line_no: int
    operator: str
    description: str | None = None


@pytest.mark.asyncio
async def test_strengthen_tests_for_survivors_success(tmp_path: Path):
    """Verify strengthen_tests_for_survivors preserves existing tests and writes strengthened code."""
    slice_spec = SliceSpec(
        index=2,
        title="Discount Engine",
        goal="Compute discounts",
        files_to_create=["discount.py"],
        files_to_modify=[],
        test_file="tests/test_discount.py",
        estimated_loc=80,
    )
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_discount.py"
    test_file.write_text(
        "import pytest\n\n"
        "def test_basic_discount():\n"
        "    assert True\n\n"
        "@pytest.mark.asyncio\n"
        "async def test_async_discount():\n"
        "    assert True\n",
        encoding="utf-8",
    )

    strengthened = (
        "<think>Target boundary at price == 100</think>\n"
        "```python\n"
        "import pytest\n\n"
        "def test_basic_discount():\n"
        "    assert 10 == 10\n\n"
        "@pytest.mark.asyncio\n"
        "async def test_async_discount():\n"
        "    assert 20 == 20\n\n"
        "def test_boundary_discount():\n"
        "    assert 100 > 99\n"
        "```"
    )

    mutants = [
        _DummyMutant(file_path="discount.py", line_no=14, operator="RelationalOp", description=">= to >"),
        {"file_path": "discount.py", "line_no": 20, "operator": "BinOp"},
    ]

    with patch("coding_harness.asdd.test_author.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {
            "strengthened_test_code": strengthened,
            "rationale": "Added boundary assertion at 100.",
        }

        ok, decision = await strengthen_tests_for_survivors(
            worktree=tmp_path,
            slice_spec=slice_spec,
            surviving_mutants=mutants,
            run_id="run-mut-1",
        )

    assert ok is True
    assert decision is not None
    assert decision.run_id == "run-mut-1"
    assert "boundary" in decision.rationale.lower()
    written = test_file.read_text(encoding="utf-8")
    assert "def test_boundary_discount():" in written
    assert "<think>" not in written
    assert "\r" not in written
    prompt_arg = mock_llm.call_args.kwargs["user_prompt"]
    assert "discount.py:14 [RelationalOp]" in prompt_arg
    assert "discount.py:20 [BinOp]" in prompt_arg


@pytest.mark.asyncio
async def test_strengthen_tests_for_survivors_fails_closed_when_test_dropped(tmp_path: Path):
    """Verify strengthen_tests_for_survivors fails closed if LLM deletes an existing test."""
    slice_spec = SliceSpec(
        index=2,
        title="Discount Engine",
        goal="Compute discounts",
        files_to_create=["discount.py"],
        files_to_modify=[],
        test_file="tests/test_discount.py",
        estimated_loc=80,
    )
    test_dir = tmp_path / "tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test_discount.py"
    original = "def test_keep_me():\n    assert 1 == 1\n\ndef test_also_keep_me():\n    assert 2 == 2\n"
    test_file.write_text(original, encoding="utf-8")

    mutants = [_DummyMutant(file_path="discount.py", line_no=10, operator="BinOp")]

    with patch("coding_harness.asdd.test_author.call_structured_llm", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = {
            "strengthened_test_code": "def test_keep_me():\n    assert 1 == 1\n",
            "rationale": "Oops dropped a test.",
        }

        ok, decision = await strengthen_tests_for_survivors(
            worktree=tmp_path,
            slice_spec=slice_spec,
            surviving_mutants=mutants,
        )

    assert ok is False
    assert decision is None
    assert test_file.read_text(encoding="utf-8") == original
