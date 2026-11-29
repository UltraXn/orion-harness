"""Structured LLM call helper for the ASDD pipeline."""

from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any

from coding_harness.llm import HybridInferenceEngine

logger = logging.getLogger("orionXn.coding_harness.asdd.llm")

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


async def call_structured_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    response_schema: dict[str, Any] | None = None,
    timeout: float = 90.0,
    forced_provider: str = "omniroute",
) -> str | dict[str, Any]:
    """Call inference engine with strict provider and no emergency prompt truncation."""
    del response_schema
    engine = HybridInferenceEngine()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        res = await engine.chat_completion(
            messages=messages,
            forced_provider=forced_provider,
            strict_provider=True,
            allow_emergency_recovery=False,
            timeout_override=timeout,
        )
    finally:
        close_fn = getattr(engine, "close", None)
        if callable(close_fn):
            close_result = close_fn()
            if inspect.isawaitable(close_result):
                await close_result

    choices = res.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices returned by inference provider: {res}")

    raw_content = choices[0].get("message", {}).get("content", "")
    content = raw_content or ""
    if isinstance(content, str):
        content_str = _THINK_RE.sub("", content).strip()
        if content_str.startswith("```json") and content_str.endswith("```"):
            content_str = content_str[7:-3].strip()
        elif content_str.startswith("```") and content_str.endswith("```"):
            content_str = content_str[3:-3].strip()

        try:
            return json.loads(content_str)
        except json.JSONDecodeError:
            return content_str
    return content
