"""orion_tools/hashline.py — Editor de archivos basado en hashes de línea deterministas (Hashline Editor).

Inspirado en can1357/oh-my-pi para permitir lecturas y ediciones atómicas y seguras
sin desincronización de índices ni colisiones concurrentes.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any, Optional


def compute_line_hash(line: str) -> str:
    """Calcula un hash corto determinista de 3 caracteres hexadecimales en minúscula.

    Aplica SHA-1 sobre la línea omitiendo saltos de línea finales (\\r\\n).
    """
    clean_line = line.rstrip("\r\n")
    return hashlib.sha1(clean_line.encode("utf-8"), usedforsecurity=False).hexdigest()[:3].lower()


def read_file_hashlines(path: str | Path, start_line: int = 1, max_lines: int = 200) -> str:
    """Lee un archivo en UTF-8 y devuelve un rango de líneas prefijadas con L{line_no}:{hash3}.

    Formato por línea:
        L{line_no}:{hash3} | {line_content}

    Args:
        path: Ruta al archivo.
        start_line: Línea de inicio (1-indexed).
        max_lines: Cantidad máxima de líneas a devolver.

    Returns:
        Líneas formateadas unidas por \\n, o cadena vacía si no hay contenido en el rango.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    content = p.read_text(encoding="utf-8", errors="replace")
    if not content:
        return ""

    raw_lines = content.splitlines()
    total_lines = len(raw_lines)

    start_idx = max(1, start_line)
    if max_lines <= 0 or start_idx > total_lines:
        return ""

    end_idx = min(start_idx + max_lines - 1, total_lines)
    formatted = [
        f"L{idx}:{compute_line_hash(raw_lines[idx - 1])} | {raw_lines[idx - 1]}"
        for idx in range(start_idx, end_idx + 1)
    ]
    return "\n".join(formatted)


def _validate_line_hash(line_no: int, expected_hash: str, lines: list[str]) -> Optional[str]:
    """Valida que una línea específica exista y su hash coincida con el esperado."""
    if line_no < 1 or line_no > len(lines):
        actual_line = "<line out of range>"
        actual_hash = "<missing>"
        return (
            f"Hash mismatch at line {line_no}: expected '{expected_hash}', "
            f"got '{actual_hash}' (content: {actual_line[:60]!r})"
        )

    actual_line = lines[line_no - 1]
    actual_hash = compute_line_hash(actual_line)
    if expected_hash.lower() != actual_hash.lower():
        return (
            f"Hash mismatch at line {line_no}: expected '{expected_hash}', "
            f"got '{actual_hash}' (content: {actual_line[:60]!r})"
        )
    return None


def _check_edit_overlaps(edits: list[dict[str, Any]]) -> Optional[str]:
    """Detecta rangos solapados o rangos invertidos entre operaciones de edición."""
    ranges: list[tuple[int, int]] = []
    for edit in edits:
        s = edit["start_line"]
        e = edit.get("end_line")
        end_val = s if e is None else e
        if end_val < s:
            return f"Invalid line range: start_line {s} > end_line {end_val}"
        ranges.append((s, end_val))

    ranges.sort(key=lambda r: (r[0], r[1]))
    max_end = -1
    for s, e in ranges:
        if s <= max_end:
            return "Overlapping edit ranges detected"
        max_end = max(max_end, e)
    return None


def _validate_all_edits(edits: list[dict[str, Any]], lines: list[str]) -> Optional[str]:
    """Valida estructura, límites y hashes de todas las operaciones antes de aplicar."""
    if not isinstance(edits, list):
        return "Edits must be a list of edit operations"

    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            return f"Edit at index {idx} must be a dictionary"
        if "start_line" not in edit or not isinstance(edit["start_line"], int):
            return f"Edit at index {idx} has invalid or missing 'start_line'"
        if "start_hash" not in edit or not isinstance(edit["start_hash"], str):
            return f"Edit at index {idx} has invalid or missing 'start_hash'"

    overlap_err = _check_edit_overlaps(edits)
    if overlap_err:
        return overlap_err

    for edit in edits:
        s_line = edit["start_line"]
        s_hash = edit["start_hash"]
        err = _validate_line_hash(s_line, s_hash, lines)
        if err:
            return err

        e_line = edit.get("end_line")
        e_hash = edit.get("end_hash")
        if e_line is not None and e_line != s_line:
            if e_hash is not None:
                err = _validate_line_hash(e_line, e_hash, lines)
                if err:
                    return err
            elif e_line > len(lines):
                return (
                    f"Hash mismatch at line {e_line}: expected '<any>', "
                    f"got '<missing>' (content: '<line out of range>')"
                )

    return None


def apply_hashline_edits(path: str | Path, edits: list[dict[str, Any]]) -> dict[str, Any]:
    """Aplica una lista de ediciones atómicas con validación de hashes sobre el archivo en path.

    Si cualquier hash falla o se detecta solapamiento, aborta sin tocar el archivo.

    Args:
        path: Ruta al archivo.
        edits: Lista de dicts con start_line, start_hash, opcional end_line, end_hash, y new_content.

    Returns:
        Dict con {"ok": True, "edits_applied": int, "new_total_lines": int}
        o {"ok": False, "error": str}.
    """
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {path}"}

    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"ok": False, "error": f"Could not read file: {exc}"}

    lines = content.splitlines()

    validation_error = _validate_all_edits(edits, lines)
    if validation_error:
        return {"ok": False, "error": validation_error}

    if not edits:
        return {"ok": True, "edits_applied": 0, "new_total_lines": len(lines)}

    sorted_edits = sorted(edits, key=lambda e: e["start_line"], reverse=True)
    new_lines = list(lines)

    for edit in sorted_edits:
        s = edit["start_line"]
        e_raw = edit.get("end_line")
        e = s if e_raw is None else e_raw
        new_content = edit.get("new_content", "")
        replacement = [] if new_content == "" else new_content.splitlines()
        new_lines[s - 1 : e] = replacement

    output_text = "\n".join(new_lines)
    if new_lines:
        output_text += "\n"

    try:
        p.write_text(output_text, encoding="utf-8")
    except Exception as exc:
        return {"ok": False, "error": f"Failed to write file: {exc}"}

    return {"ok": True, "edits_applied": len(edits), "new_total_lines": len(new_lines)}


async def tool_read_hashlines(
    path: str,
    permission_level: int = 0,
    start_line: int = 1,
    max_lines: int = 200,
) -> str:
    """Lee un rango de líneas de un archivo con hashes deterministas de 3 caracteres por línea."""
    if permission_level != 0:
        return "❌ ACCESO DENEGADO: Lectura de archivos restringida al Creador."

    def _sync_read() -> str:
        p = Path(path)
        if not p.is_file():
            return f"❌ El archivo '{path}' no existe."
        return read_file_hashlines(p, start_line=start_line, max_lines=max_lines)

    try:
        return await asyncio.to_thread(_sync_read)
    except Exception as exc:
        return f"❌ Error leyendo archivo: {exc}"


async def tool_edit_hashlines(
    path: str,
    edits: list[dict[str, Any]],
    permission_level: int = 0,
) -> str:
    """Aplica ediciones atómicas validadas por hashline a un archivo."""
    if permission_level != 0:
        return "❌ ACCESO DENEGADO: Escritura de archivos restringida al Creador."

    try:
        result = await asyncio.to_thread(apply_hashline_edits, path, edits)
        if result.get("ok"):
            edits_applied = result.get("edits_applied", len(edits))
            new_lines = result.get("new_total_lines", 0)
            return (
                f"✅ Archivo '{path}' editado con éxito "
                f"({edits_applied} ediciones aplicadas, {new_lines} líneas totales)."
            )
        error_msg = result.get("error", "Error desconocido")
        return f"❌ Error aplicando ediciones en '{path}': {error_msg}"
    except Exception as exc:
        return f"❌ Error ejecutando edición: {exc}"
