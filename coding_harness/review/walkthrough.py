"""Generador de Walkthrough y resúmenes del cambio (§7 de docs/judgment_day_ai_design.md).

Produce el resumen general de la revisión:
- Título con estadísticas de archivos y líneas (+X / −Y).
- Explicación en lenguaje natural del cambio general.
- Tabla descriptiva de cambios por archivo.
- Nivel de riesgo estimado y esfuerzo de revisión requerido.
- Lista explícita de archivos no revisados cuando se excede el presupuesto (§9.1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .backends import ReviewBackend
from .diff import FileDiff
from .schema import ReviewFinding


@dataclass
class FileChangeSummary:
    file: str
    change: str

    def to_dict(self) -> dict[str, str]:
        return {"file": self.file, "change": self.change}


@dataclass
class Walkthrough:
    title: str
    summary: str
    file_changes: list[FileChangeSummary] = field(default_factory=list)
    risk: str = "bajo"
    estimated_effort: str = "1/5 (~5 min)"
    unreviewed_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "file_changes": [fc.to_dict() for fc in self.file_changes],
            "risk": self.risk,
            "estimated_effort": self.estimated_effort,
            "unreviewed_files": list(self.unreviewed_files),
        }


def _calculate_diff_stats(file_diffs: list[FileDiff]) -> tuple[int, int, int]:
    """Calcula (archivos, lineas_añadidas, lineas_borradas)."""
    total_added = 0
    total_deleted = 0
    for fd in file_diffs:
        for hunk in fd.hunks:
            total_added += len(hunk.added_lines())
            total_deleted += sum(1 for line in hunk.lines if line.kind == "-")
    return len(file_diffs), total_added, total_deleted


def _deterministic_fallback(
    file_diffs: list[FileDiff],
    findings: list[ReviewFinding],
    title: str,
    unreviewed: list[str],
) -> Walkthrough:
    """Genera un walkthrough determinista sin requerir backend LLM."""
    file_count, total_added, total_deleted = _calculate_diff_stats(file_diffs)

    file_changes: list[FileChangeSummary] = []
    for fd in file_diffs:
        added = sum(len(h.added_lines()) for h in fd.hunks)
        deleted = sum(sum(1 for line in h.lines if line.kind == "-") for h in fd.hunks)
        change_desc = {
            "added": f"Nuevo archivo (+{added})",
            "deleted": f"Archivo eliminado (−{deleted})",
            "renamed": f"Archivo renombrado (+{added} / −{deleted})",
        }.get(fd.status, f"Modificación (+{added} / −{deleted})")
        file_changes.append(FileChangeSummary(file=fd.path, change=change_desc))

    if file_count == 0:
        summary = "No se detectaron cambios en el diff."
        risk = "bajo (sin cambios)"
        effort = "1/5 (~1 min)"
    else:
        summary = f"Modificación de {file_count} archivos (+{total_added} / −{total_deleted})."
        crit_count = sum(1 for f in findings if f.severity.lower() == "critical")
        maj_count = sum(1 for f in findings if f.severity.lower() == "major")

        if crit_count > 0:
            risk = f"alto ({crit_count} defecto(s) crítico(s) detectado(s))"
            effort = "4/5 (~30 min)"
        elif maj_count > 0:
            risk = f"medio ({maj_count} defecto(s) mayor(es) detectado(s))"
            effort = "3/5 (~20 min)"
        else:
            risk = "bajo (cambios menores o sin defectos bloqueantes)"
            effort = "2/5 (~10 min)"

    return Walkthrough(
        title=title,
        summary=summary,
        file_changes=file_changes,
        risk=risk,
        estimated_effort=effort,
        unreviewed_files=list(unreviewed),
    )


async def generate_walkthrough(
    file_diffs: list[FileDiff],
    findings: list[ReviewFinding],
    backend: ReviewBackend | None = None,
    unreviewed_files: list[str] | None = None,
) -> Walkthrough:
    """Genera el Walkthrough del cambio (§7 de docs/judgment_day_ai_design.md)."""
    unreviewed = list(unreviewed_files or [])
    file_count, total_added, total_deleted = _calculate_diff_stats(file_diffs)
    title = f"## 📋 Walkthrough — {file_count} archivos, +{total_added} / −{total_deleted}"

    if backend is None or file_count == 0:
        return _deterministic_fallback(file_diffs, findings, title, unreviewed)

    # Preparar resumen de archivos para el prompt
    files_info: list[str] = []
    for fd in file_diffs:
        f_findings = [f.title for f in findings if f.file == fd.path]
        findings_hint = f" (hallazgos: {', '.join(f_findings)})" if f_findings else ""
        added = sum(len(h.added_lines()) for h in fd.hunks)
        deleted = sum(sum(1 for line in h.lines if line.kind == "-") for h in fd.hunks)
        files_info.append(f"- {fd.path} [{fd.status}, +{added}/-{deleted}]{findings_hint}")

    files_str = "\n".join(files_info)

    prompt = (
        "Eres un revisor de código senior para el proyecto OrionXn.\n"
        "Genera un resumen tipo Walkthrough (§7 de docs/judgment_day_ai_design.md) para el conjunto "
        "de archivos modificados.\n\n"
        f"Archivos:\n{files_str}\n\n"
        "Responde estrictamente en formato JSON con la siguiente estructura:\n"
        "{\n"
        '  "summary": "<Resumen global del objetivo del cambio en 1-2 frases>",\n'
        '  "file_changes": [\n'
        '    {"file": "<ruta>", "change": "<descripción breve y precisa del cambio>"}\n'
        "  ],\n"
        '  "risk": "<bajo | medio | alto> (<motivo breve>)",\n'
        '  "estimated_effort": "<X/5 (~Y min)>"\n'
        "}"
    )

    try:
        raw_response = await backend.generate_review(prompt)
        raw_clean = raw_response.strip()
        if raw_clean.startswith("```"):
            lines = raw_clean.split("\n")
            if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
                raw_clean = "\n".join(lines[1:-1]).strip()

        data = json.loads(raw_clean)
        if isinstance(data, dict):
            summary = str(data.get("summary") or "").strip()
            raw_changes = data.get("file_changes") or []
            file_changes: list[FileChangeSummary] = [
                FileChangeSummary(file=str(item["file"]), change=str(item["change"]))
                for item in raw_changes
                if isinstance(item, dict) and "file" in item and "change" in item
            ]

            risk = str(data.get("risk") or "medio")
            effort = str(data.get("estimated_effort") or "2/5 (~15 min)")

            if summary and file_changes:
                return Walkthrough(
                    title=title,
                    summary=summary,
                    file_changes=file_changes,
                    risk=risk,
                    estimated_effort=effort,
                    unreviewed_files=unreviewed,
                )
    except Exception:
        pass

    return _deterministic_fallback(file_diffs, findings, title, unreviewed)
