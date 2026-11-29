"""Contrato de un comentario de revisión (§5 de docs/judgment_day_ai_design.md).

`validate_finding` es la única puerta de entrada para datos externos (salida del LLM, JSON de otra máquina):
devuelve un `ReviewFinding` o lanza `InvalidFindingError` con todos los motivos. `finding_json_schema()` exporta
el mismo contrato como JSON Schema (para `agy --json-schema` o salidas estructuradas de OmniRoute).
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import Any

SEVERITIES = ("critical", "major", "minor", "nit")
CATEGORIES = ("bug", "security", "concurrency", "performance", "contract", "test", "maintainability", "style")

_TEXT_FIELDS = ("id", "file", "title", "body", "evidence", "source")
_REQUIRED = (*_TEXT_FIELDS, "line_start", "line_end", "severity", "category", "confidence")


@dataclass
class ReviewFinding:
    id: str
    file: str
    line_start: int
    line_end: int
    severity: str
    category: str
    title: str
    body: str
    evidence: str
    confidence: float
    source: str
    suggestion: str | None = None
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class InvalidFindingError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("comentario inválido: " + "; ".join(errors))


_TEXT = {"type": "string", "pattern": r"\S"}
_LINE = {"type": "integer", "minimum": 1}
_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ReviewFinding",
    "type": "object",
    "properties": {
        "id": _TEXT,
        "file": _TEXT,
        "line_start": _LINE,
        "line_end": _LINE,
        "severity": {"type": "string", "enum": list(SEVERITIES)},
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "title": _TEXT,
        "body": _TEXT,
        "evidence": _TEXT,
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "source": _TEXT,
        "suggestion": {"type": ["string", "null"]},
        "verified": {"type": "boolean"},
    },
    "required": list(_REQUIRED),
    "additionalProperties": False,
}


def finding_json_schema() -> dict[str, Any]:
    return copy.deepcopy(_SCHEMA)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_finding(data: Any) -> ReviewFinding:
    if not isinstance(data, dict):
        raise InvalidFindingError([f"se esperaba un objeto JSON, llegó {type(data).__name__}"])

    errors = [f"campo desconocido '{k}'" for k in data if k not in _SCHEMA["properties"]]
    errors += [f"falta el campo '{k}'" for k in _REQUIRED if k not in data]

    for key in _TEXT_FIELDS:
        if key in data and not (isinstance(data[key], str) and data[key].strip()):
            errors.append(f"'{key}' debe ser texto no vacío")
    for key, allowed in (("severity", SEVERITIES), ("category", CATEGORIES)):
        if key in data and data[key] not in allowed:
            errors.append(f"'{key}' = {data[key]!r} no es uno de {'|'.join(allowed)}")

    start, end = data.get("line_start"), data.get("line_end")
    for key, value in (("line_start", start), ("line_end", end)):
        if key in data and not (_is_int(value) and value >= 1):
            errors.append(f"'{key}' debe ser un entero >= 1, llegó {value!r}")
    if _is_int(start) and _is_int(end) and start >= 1 and end < start:
        errors.append(f"'line_end' ({end}) es menor que 'line_start' ({start})")

    conf = data.get("confidence")
    if "confidence" in data and not (
        isinstance(conf, int | float) and not isinstance(conf, bool) and 0 <= conf <= 1  # NaN e inf no pasan
    ):
        errors.append(f"'confidence' debe ser un número entre 0 y 1, llegó {conf!r}")
    if data.get("suggestion") is not None and not isinstance(data["suggestion"], str):
        errors.append("'suggestion' debe ser texto (diff unificado) o null")
    if "verified" in data and not isinstance(data["verified"], bool):
        errors.append(f"'verified' debe ser true o false, llegó {data['verified']!r}")

    if errors:
        raise InvalidFindingError(errors)
    return ReviewFinding(**data)
