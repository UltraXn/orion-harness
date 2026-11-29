from __future__ import annotations

from collections.abc import Callable
from typing import Any

from coding_harness.backends.acp_cli import (
    OPENCODE_ENV_ALLOW,
    PI_ENV_ALLOW,
    ACPClientSession,
    OpenCodeBackend,
    PiBackend,
)
from coding_harness.backends.claude_code import (
    CLAUDE_ENV_ALLOW,
    DEFAULT_ALLOWED_TOOLS,
    ClaudeCodeBackend,
)
from coding_harness.contracts import BackendKind, CodingBackend

BackendFactory = Callable[..., CodingBackend]

BACKEND_REGISTRY: dict[BackendKind, BackendFactory] = {}


def _coerce_backend_kind(kind: BackendKind | str) -> BackendKind:
    if isinstance(kind, BackendKind):
        return kind
    return BackendKind(kind)


def register_backend(
    kind: BackendKind | str,
    factory: BackendFactory,
    *,
    overwrite: bool = True,
) -> None:
    """Register a CodingBackend factory/class for the given BackendKind."""
    resolved_kind = _coerce_backend_kind(kind)
    if not callable(factory):
        raise TypeError(f"Backend factory for {resolved_kind.value!r} must be callable")
    if not overwrite and resolved_kind in BACKEND_REGISTRY:
        raise ValueError(f"Backend {resolved_kind.value!r} is already registered")
    BACKEND_REGISTRY[resolved_kind] = factory


def create_backend(kind: BackendKind | str, /, **kwargs: Any) -> CodingBackend:
    """Instantiate a registered CodingBackend for the given BackendKind."""
    resolved_kind = _coerce_backend_kind(kind)
    factory = BACKEND_REGISTRY.get(resolved_kind)
    if factory is None:
        registered = ", ".join(k.value for k in BACKEND_REGISTRY) or "none"
        raise KeyError(f"Backend {resolved_kind.value!r} is not registered yet (registered: {registered})")
    return factory(**kwargs)


def list_registered_backends() -> list[BackendKind]:
    """Return all currently registered BackendKind entries."""
    return list(BACKEND_REGISTRY.keys())


register_backend(BackendKind.OPENCODE, OpenCodeBackend)
register_backend(BackendKind.PI, PiBackend)
register_backend(BackendKind.CLAUDE_CODE, ClaudeCodeBackend)

__all__ = [
    "BACKEND_REGISTRY",
    "CLAUDE_ENV_ALLOW",
    "DEFAULT_ALLOWED_TOOLS",
    "OPENCODE_ENV_ALLOW",
    "PI_ENV_ALLOW",
    "ACPClientSession",
    "BackendFactory",
    "ClaudeCodeBackend",
    "OpenCodeBackend",
    "PiBackend",
    "create_backend",
    "list_registered_backends",
    "register_backend",
]
