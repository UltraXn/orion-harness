import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import tomllib

from coding_harness.llm import HybridInferenceEngine
from coding_harness.odd import ODDEngine


def test_odd_engine_create_ledger_no_tier_duplication(tmp_path: Path):
    template_content = (
        "# ODD Ledger — [Nombre de la Feature / Refactor]\n\n"
        "- **Fecha:** YYYY-MM-DD\n"
        "- **Complejidad:** Tier 2 (Media) | Tier 3 (Arquitectural)\n"
        "- **Rama / Worktree:** `feat/...` o `fix/...`\n"
        "- **Estado:** local\n"
    )
    odd_dir = tmp_path / ".superpowers" / "odd"
    odd_dir.mkdir(parents=True, exist_ok=True)
    (odd_dir / "TEMPLATE.md").write_text(template_content, encoding="utf-8")

    engine = ODDEngine(workspace_root=tmp_path)
    ledger_path = engine.create_ledger("test-feature", tier=3, branch="feat/test")

    content = ledger_path.read_text(encoding="utf-8")
    assert "- **Complejidad:** Tier 3 (Arquitectural / Core)" in content
    assert "Tier 3 (Arquitectural / Core) |" not in content
    assert "| Tier 3" not in content
    # Assert single line for complexity
    matches = re.findall(r"- \*\*Complejidad:\*\*.*", content)
    assert len(matches) == 1
    assert matches[0] == "- **Complejidad:** Tier 3 (Arquitectural / Core)"


def test_pyproject_toml_includes_coding_harness():
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    wheel_cfg = data.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
    packages = wheel_cfg.get("packages", [])
    only_include = wheel_cfg.get("only-include", [])

    assert "coding_harness" in packages, "coding_harness must be in wheel packages"
    assert "coding_harness" in only_include, "coding_harness must be in wheel only-include"


@pytest.mark.asyncio
async def test_inference_chat_completion_strict_provider_and_no_emergency_recovery():
    engine = HybridInferenceEngine()

    # Verify signature accepts the keyword-only parameters
    import inspect

    sig = inspect.signature(engine.chat_completion)
    assert "strict_provider" in sig.parameters
    assert sig.parameters["strict_provider"].default is False
    assert "allow_emergency_recovery" in sig.parameters
    assert sig.parameters["allow_emergency_recovery"].default is True
    assert "timeout_override" in sig.parameters
    assert sig.parameters["timeout_override"].default is None

    # When strict_provider is True with a forced provider that fails, it raises without fallback
    with patch.object(engine, "_call_openai_compatible", new_callable=AsyncMock) as mock_call:
        mock_call.side_effect = RuntimeError("Omniroute 429 rate limit")
        with pytest.raises(RuntimeError, match="Omniroute 429 rate limit"):
            await engine.chat_completion(
                messages=[{"role": "user", "content": "hello"}],
                forced_provider="omniroute",
                strict_provider=True,
                allow_emergency_recovery=False,
                timeout_override=45.0,
            )
        # Should have called only once (no fallback)
        assert mock_call.call_count == 1
