"""Anclaje determinista de comentarios (§6.1 de docs/judgment_day_ai_design.md).

Un comentario se acepta solo si su `evidence`, normalizando espacios, aparece en el archivo post-cambio dentro
de `line_start..line_end ± TOLERANCE`, y si ese rango toca algún hunk del diff. Si la evidencia no está, es una
posible alucinación (`dropped:unanchored`); si está pero lejos de lo que cambió, `dropped:outside-hunk`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from .diff import Hunk
from .schema import ReviewFinding

ANCHORED = "anchored"
DROPPED_UNANCHORED = "dropped:unanchored"
DROPPED_OUTSIDE_HUNK = "dropped:outside-hunk"
TOLERANCE = 3

_WS = re.compile(r"\s+")
_PREFIX_RE = re.compile(r"^(?:L\d+[:\s]*)?(?:[+\->]\s+)?")


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _clean_evidence(text: str) -> str:
    cleaned = _PREFIX_RE.sub("", text.strip())
    return _normalize(cleaned)


def anchor_finding(
    finding: ReviewFinding,
    content: str,
    hunks: Iterable[Hunk],
    modified_symbols: Iterable[Any] | None = None,
) -> str:
    """Devuelve ANCHORED, DROPPED_UNANCHORED o DROPPED_OUTSIDE_HUNK. La evidencia se comprueba primero."""
    evidence = _normalize(finding.evidence)
    cleaned = _clean_evidence(finding.evidence)
    lines = content.split("\n")  # corte exacto por salto de linea para no alterar la numeracion
    lo = max(finding.line_start - TOLERANCE, 1)
    window = _normalize("\n".join(lines[lo - 1 : finding.line_end + TOLERANCE]))

    evidence_found = (evidence and evidence in window) or (cleaned and cleaned in window)
    if not evidence_found:
        return DROPPED_UNANCHORED

    for hunk in hunks:
        first, last = hunk.new_span()
        if finding.line_start <= last and finding.line_end >= first:
            return ANCHORED

    if modified_symbols:
        for sym in modified_symbols:
            # Una clase no ancla: un cog es una sola clase y aceptaría cualquier línea del archivo.
            # Sus métodos modificados sí aparecen como símbolos propios.
            if getattr(sym, "kind", None) == "class":
                continue
            s_start = getattr(sym, "line_start", None)
            s_end = getattr(sym, "line_end", None)
            if (
                s_start is not None
                and s_end is not None
                and finding.line_start <= s_end
                and finding.line_end >= s_start
            ):
                return ANCHORED

    return DROPPED_OUTSIDE_HUNK
