"""Backends de inferencia para Judgment Day AI (§3 y §9 de docs/judgment_day_ai_design.md).

Define el protocolo ReviewBackend y sus implementaciones:
- FakeBackend: backend determinista y offline para pruebas y TDD.
- OmniRouteBackend: backend por defecto para producción vía inference.engine.
- AgyBackend: backend profundo opcional para F8 (Rigel, agy --deep).
"""

from __future__ import annotations

import abc
import asyncio
import json
from typing import Any


class ReviewBackend(abc.ABC):
    """Interfaz base para backends de inferencia de revisión."""

    @abc.abstractmethod
    async def generate_review(self, prompt: str, schema: dict[str, Any] | None = None) -> str:
        """Genera la respuesta del modelo en formato JSON para el prompt dado."""
        raise NotImplementedError


class FakeBackend(ReviewBackend):
    """Backend simulado para tests unitarios y suites sin conexión de red."""

    def __init__(
        self,
        responses: list[Any] | dict[str, Any] | None = None,
        default_response: str = "[]",
    ):
        self.responses_list: list[Any] = list(responses) if isinstance(responses, list | tuple) else []
        self.responses_map: dict[str, Any] = dict(responses) if isinstance(responses, dict) else {}
        self.default_response: str = default_response
        self.prompts: list[str] = []
        self.schemas: list[dict[str, Any] | None] = []
        self.call_count: int = 0

    @property
    def responses(self) -> list[Any]:
        return self.responses_list

    @responses.setter
    def responses(self, val: list[Any]) -> None:
        self.responses_list = list(val)

    async def generate_review(self, prompt: str, schema: dict[str, Any] | None = None) -> str:
        self.call_count += 1
        self.prompts.append(prompt)
        self.schemas.append(schema)

        # 1. Si hay respuestas por mapeo de claves (substring match en prompt)
        if self.responses_map:
            for pattern, resp in list(self.responses_map.items()):
                if pattern in prompt:
                    item = (resp.pop(0) if resp else self.default_response) if isinstance(resp, list) else resp
                    if isinstance(item, Exception):
                        raise item
                    return str(item)

        # 2. Si hay lista secuencial
        if self.responses_list:
            item = self.responses_list.pop(0)
            if isinstance(item, Exception):
                raise item
            return str(item)

        return self.default_response


class OmniRouteBackend(ReviewBackend):
    """Backend principal vía OmniRoute (inference.engine) con temperatura 0."""

    def __init__(
        self,
        model: str = "antigravity/gemini-3.8-flash-tiered",
        temperature: float = 0.0,
        timeout: float = 60.0,
        forced_provider: str = "omniroute",
        max_tokens: int = 8192,
        strict_provider: bool = False,
        system_prompt: str | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        # Proveedor que encabeza la cadena de inference (claude, groq, deepseek...): el verificador Goldfish
        # usa uno distinto al del revisor para no compartir sus sesgos. Si no tiene API key, la cadena sigue.
        self.forced_provider = forced_provider
        self.max_tokens = max_tokens
        self.strict_provider = strict_provider
        self.system_prompt = system_prompt

    async def generate_review(self, prompt: str, schema: dict[str, Any] | None = None) -> str:
        from coding_harness.llm import engine

        sys_prompt = (
            self.system_prompt
            if self.system_prompt is not None
            else (
                "Eres un revisor de código senior para OrionXn. "
                "Analiza el contexto y emite tus hallazgos estrictamente en JSON."
            )
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]

        # chat_completion no acepta `model`: el modelo lo elige la cadena de OmniRoute. self.model queda como
        # etiqueta (clave de caché / reportes).
        res = await engine.chat_completion(
            messages=messages,
            forced_provider=self.forced_provider,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            strict_provider=self.strict_provider,
            timeout_override=self.timeout,
        )

        if isinstance(res, dict) and "choices" in res and res["choices"]:
            return res["choices"][0].get("message", {}).get("content") or "[]"
        return str(res)


class AgyBackend(ReviewBackend):
    """Backend para modo profundo agy --deep (fase F8).

    Invoca el CLI 'agy' con el prompt y esquema JSON provistos.
    Si 'agy' falla (no está instalado, timeout o error de ejecución), realiza
    un fallback automático y transparente a OmniRouteBackend.
    """

    def __init__(
        self,
        model: str = "inherit",
        fallback_backend: ReviewBackend | None = None,
        timeout: float = 60.0,
    ):
        self.model = model
        self.timeout = timeout
        self.fallback = fallback_backend or OmniRouteBackend()

    async def _execute_agy(self, prompt: str, schema: dict[str, Any] | None = None) -> str:
        cmd = ["agy", "-p", prompt, "--model", self.model]
        if schema:
            cmd.extend(["--json-schema", json.dumps(schema)])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
        except asyncio.TimeoutError as err:
            proc.kill()
            raise RuntimeError(f"Timeout de {self.timeout}s alcanzado ejecutando agy CLI") from err

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"agy CLI finalizó con error ({proc.returncode}): {err_msg}")

        return stdout.decode("utf-8", errors="replace").strip()

    async def generate_review(self, prompt: str, schema: dict[str, Any] | None = None) -> str:
        try:
            return await self._execute_agy(prompt, schema)
        except Exception:
            return await self.fallback.generate_review(prompt, schema)
