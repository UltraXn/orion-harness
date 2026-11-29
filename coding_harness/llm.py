"""Standalone async OpenAI-compatible inference engine for orion-harness."""

from __future__ import annotations

import logging
import os
from typing import Any

import aiohttp

logger = logging.getLogger("orion_harness.llm")


class HybridInferenceEngine:
    """Async OpenAI-compatible chat completions client with strict-provider semantics."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 90.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("ORION_HARNESS_BASE_URL")
            or os.getenv("OMNIROUTE_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "http://127.0.0.1:20128/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.getenv("ORION_HARNESS_API_KEY")
            or os.getenv("OMNIROUTE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        self.model = (
            model
            or os.getenv("ORION_HARNESS_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        self.timeout = timeout

    async def _call_openai_compatible(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        timeout_override: float | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        endpoint = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        effective_timeout = aiohttp.ClientTimeout(total=timeout_override or self.timeout)
        async with aiohttp.ClientSession(timeout=effective_timeout) as session:
            async with session.post(endpoint, json=payload, headers=headers) as resp:
                body_text = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(
                        f"Inference endpoint HTTP {resp.status}: {body_text[:400]}"
                    )
                return await resp.json()

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        forced_provider: str | None = "omniroute",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        strict_provider: bool = False,
        allow_emergency_recovery: bool = True,
        timeout_override: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        model: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        del forced_provider, strict_provider, allow_emergency_recovery
        return await self._call_openai_compatible(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            timeout_override=timeout_override,
            **extra,
        )

    async def close(self) -> None:
        return None


engine = HybridInferenceEngine()
