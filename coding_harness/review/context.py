"""Constructor de contexto por archivo (§4 de docs/judgment_day_ai_design.md).

Orden de prioridad con presupuesto de tokens (~12 000 tokens, caracteres/4):
1. Hunks del diff con numeración nueva (L120 + nuevo código) [MÁXIMA PRIORIDAD].
2. Archivo post-cambio completo o ventanas de ±60 líneas + definiciones de primer nivel (AST).
3. Símbolos tocados (firma, docstring) y llamadores (grep, máx 8 sitios con 2 líneas).
4. Reglas por ruta (.judgment.yaml + AGENTS.md / CLAUDE.md).
5. Lecciones de fallos relevantes (FTS5 sobre agent_reflections en hermes_memory.db).
6. Aprendizajes previos (placeholder F6).
7. Hallazgos deterministas ya reportados (no repetir).

Recorte desde abajo (7 -> 6 -> 5 -> 4 -> 3 -> 2) al rebasar el presupuesto.
"""

from __future__ import annotations

import ast
import os
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .diff import FileDiff, Hunk
from .rules import JudgmentRules, load_judgment_rules


@dataclass
class ModifiedSymbol:
    name: str
    kind: str  # function | async_function | class
    line_start: int
    line_end: int
    signature: str
    docstring: str | None = None


@dataclass
class CallerSite:
    file_path: str
    line_no: int
    snippet: str


def find_modified_symbols(content: str, hunks: Iterable[Hunk]) -> list[ModifiedSymbol]:
    """Identifica qué funciones o clases (vía AST) tocan algún hunk del diff (§6.1)."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    lines = content.split("\n")
    modified: list[ModifiedSymbol] = []

    # Recolectar rangos de hunks
    hunk_spans = [h.new_span() for h in hunks]

    def _touches_hunk(start: int, end: int) -> bool:
        return any(h_start <= end and h_end >= start for h_start, h_end in hunk_spans)

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue

        start_line = node.lineno
        end_line = getattr(node, "end_lineno", node.lineno)

        if not _touches_hunk(start_line, end_line):
            continue

        if isinstance(node, ast.AsyncFunctionDef):
            kind = "async_function"
            prefix = "async def "
        elif isinstance(node, ast.FunctionDef):
            kind = "function"
            prefix = "def "
        else:
            kind = "class"
            prefix = "class "

        # Extraer firma de las líneas del archivo
        sig_line = lines[start_line - 1].strip() if start_line <= len(lines) else f"{prefix}{node.name}:"
        docstring = ast.get_docstring(node)

        modified.append(
            ModifiedSymbol(
                name=node.name,
                kind=kind,
                line_start=start_line,
                line_end=end_line,
                signature=sig_line,
                docstring=docstring,
            )
        )

    # Ordenar por línea de inicio en el archivo
    modified.sort(key=lambda s: s.line_start)
    return modified


def _scan_file_callers(
    full_path: Path,
    rel_path: str,
    def_pattern: re.Pattern,
    call_pattern: re.Pattern,
) -> list[CallerSite]:
    try:
        file_text = full_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []

    file_lines = file_text.split("\n")
    sites: list[CallerSite] = []
    for idx, line in enumerate(file_lines):
        stripped = line.strip()
        if def_pattern.match(stripped):
            continue

        if call_pattern.search(line):
            snippet_lines = [line]
            if idx + 1 < len(file_lines):
                snippet_lines.append(file_lines[idx + 1])
            snippet = "\n".join(snippet_lines)
            sites.append(
                CallerSite(
                    file_path=rel_path,
                    line_no=idx + 1,
                    snippet=snippet,
                )
            )
    return sites


def find_symbol_callers(
    symbol_name: str,
    repo_root: Path | str,
    target_file: str | None = None,
    max_callers: int = 8,
) -> list[CallerSite]:
    """Busca llamadores de `symbol_name(` en archivos Python del repositorio (máx 8 sitios, 2 líneas cada uno)."""
    root = Path(repo_root)
    if not root.is_dir():
        return []

    call_pattern = re.compile(r"\b" + re.escape(symbol_name) + r"\(")
    def_pattern = re.compile(r"^(?:async\s+def|def|class)\s+" + re.escape(symbol_name) + r"\(")
    ignored_dirs = {".git", "__pycache__", ".venv", "node_modules", "mutants", "scratch", "data", "Vault"}

    callers: list[CallerSite] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ignored_dirs and not d.startswith(".")]

        for fname in filenames:
            if not fname.endswith(".py"):
                continue

            full_path = Path(dirpath) / fname
            try:
                rel_path = full_path.relative_to(root).as_posix()
            except ValueError:
                rel_path = full_path.as_posix()

            for site in _scan_file_callers(full_path, rel_path, def_pattern, call_pattern):
                callers.append(site)
                if len(callers) >= max_callers:
                    return callers

    return callers


def query_relevant_reflections(
    db_path: Path | str | None,
    query_terms: list[str],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Consulta lecciones de fallos en agent_reflections_fts (FTS5) en hermes_memory.db con sanitización."""
    if not db_path:
        return []
    path_obj = Path(db_path)
    if not path_obj.exists():
        return []

    quoted: list[str] = []
    for term in query_terms:
        # Sanitizar para FTS5: comillas dobles escapadas y entre comillas para neutralizar caracteres especiales
        t_clean = term.replace('"', '""').strip()
        if t_clean:
            quoted.append(f'"{t_clean}"')

    if not quoted:
        return []

    fts_query = " OR ".join(quoted)

    try:
        conn = sqlite3.connect(path_obj, timeout=30.0)
        cur = conn.cursor()

        # Consulta con orden de relevancia por rank FTS5
        sql_with_rank = """
            SELECT r.reflection_id, r.category, r.context_intent, r.failed_action, r.error_signature, r.root_cause, r.corrective_fix
            FROM agent_reflections_fts f
            JOIN agent_reflections r ON f.reflection_id = r.reflection_id
            WHERE agent_reflections_fts MATCH ?
            ORDER BY f.rank
            LIMIT ?
        """
        try:
            cur.execute(sql_with_rank, (fts_query, limit))
            rows = cur.fetchall()
        except sqlite3.OperationalError:
            sql_fallback = """
                SELECT r.reflection_id, r.category, r.context_intent, r.failed_action, r.error_signature, r.root_cause, r.corrective_fix
                FROM agent_reflections_fts f
                JOIN agent_reflections r ON f.reflection_id = r.reflection_id
                WHERE agent_reflections_fts MATCH ?
                LIMIT ?
            """
            cur.execute(sql_fallback, (fts_query, limit))
            rows = cur.fetchall()

        conn.close()

        return [
            {
                "reflection_id": r[0],
                "category": r[1],
                "context_intent": r[2],
                "failed_action": r[3],
                "error_signature": r[4],
                "root_cause": r[5],
                "corrective_fix": r[6],
            }
            for r in rows
        ]
    except Exception:
        return []


def _get_top_level_definitions(content: str) -> list[str]:
    """Extrae las definiciones de primer nivel del AST para resumen estructural."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    defs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            end = getattr(node, "end_lineno", node.lineno)
            defs.append(f"def {node.name} (L{node.lineno}-L{end})")
        elif isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", node.lineno)
            defs.append(f"class {node.name} (L{node.lineno}-L{end})")
    return defs


def _merge_hunk_windows(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not windows:
        return []
    windows.sort(key=lambda w: w[0])
    merged: list[tuple[int, int]] = []
    for w in windows:
        if not merged:
            merged.append(w)
        else:
            prev_s, prev_e = merged[-1]
            if w[0] <= prev_e + 1:
                merged[-1] = (prev_s, max(prev_e, w[1]))
            else:
                merged.append(w)
    return merged


def _build_windowed_content(content: str, hunks: Iterable[Hunk], window_size: int = 60) -> str:
    """Construye ventanas de ±window_size líneas alrededor de cada hunk más definiciones de primer nivel."""
    lines = content.split("\n")
    total_lines = len(lines)
    if total_lines == 0:
        return ""

    windows: list[tuple[int, int]] = []
    for h in hunks:
        h_start, h_end = h.new_span()
        w_start = max(1, h_start - window_size)
        w_end = min(total_lines, h_end + window_size)
        windows.append((w_start, w_end))

    if not windows:
        windows = [(1, min(total_lines, window_size * 2))]

    merged = _merge_hunk_windows(windows)

    output_lines: list[str] = []

    # Incluir lista de definiciones de primer nivel
    defs = _get_top_level_definitions(content)
    if defs:
        output_lines.append(f"# Definiciones de primer nivel (AST): {', '.join(defs)}")
        output_lines.append("")

    for idx, (s, e) in enumerate(merged):
        if idx > 0:
            output_lines.append(f"... [{s - merged[idx - 1][1] - 1} líneas omitidas] ...")
        output_lines.extend(f"L{line_no}: {lines[line_no - 1]}" for line_no in range(s, e + 1))

    return "\n".join(output_lines)


@dataclass
class FileContext:
    file_path: str
    hunks_text: str
    file_content_full: str
    file_content_windowed: str
    symbols_text: str
    rules_text: str
    reflections_text: str
    learnings_text: str
    findings_text: str
    max_tokens: int = 12000

    def render(self, budget_tokens: int | None = None) -> str:
        """Ensambla el contexto completo y recorta desde abajo si supera el presupuesto."""
        limit = budget_tokens or self.max_tokens

        def _join_active(active_sections: list[tuple[str, str]]) -> str:
            blocks = [text.strip() for _, text in active_sections if text and text.strip()]
            return "\n\n".join(blocks)

        def _fits(active_sections: list[tuple[str, str]]) -> bool:
            return len(_join_active(active_sections)) // 4 <= limit

        # 1. Si entra completo con símbolos + reglas + lecciones, full (§4).
        full_sections = [
            ("P1_HUNKS", self.hunks_text),
            ("P2_FILE", self.file_content_full),
            ("P3_SYMBOLS", self.symbols_text),
            ("P4_RULES", self.rules_text),
            ("P5_REFLECTIONS", self.reflections_text),
            ("P6_LEARNINGS", self.learnings_text),
            ("P7_FINDINGS", self.findings_text),
        ]

        core_full = [
            ("P1_HUNKS", self.hunks_text),
            ("P2_FILE", self.file_content_full),
            ("P3_SYMBOLS", self.symbols_text),
            ("P4_RULES", self.rules_text),
            ("P5_REFLECTIONS", self.reflections_text),
        ]

        if _fits(core_full):
            # Cabe completo con símbolos + reglas + lecciones.
            # Intentar mantener P7 y P6 si caben en el presupuesto
            if _fits(full_sections):
                return _join_active(full_sections)
            without_p7 = [s for s in full_sections if s[0] != "P7_FINDINGS"]
            if _fits(without_p7):
                return _join_active(without_p7)
            return _join_active(core_full)

        # 2. Si no entra completo, recortar a ventanas de ±60 líneas alrededor de los hunks,
        # pero PRESERVANDO símbolos, llamadores y reglas si caben en el presupuesto de tokens,
        # antes de recortar símbolos/reglas.
        windowed_sections = [
            ("P1_HUNKS", self.hunks_text),
            ("P2_FILE", self.file_content_windowed),
            ("P3_SYMBOLS", self.symbols_text),
            ("P4_RULES", self.rules_text),
            ("P5_REFLECTIONS", self.reflections_text),
            ("P6_LEARNINGS", self.learnings_text),
            ("P7_FINDINGS", self.findings_text),
        ]

        if _fits(windowed_sections):
            return _join_active(windowed_sections)

        # Recortar desde abajo (7 -> 6 -> 5 -> 4 -> 3 -> 2 windowed)
        active = list(windowed_sections)
        for drop_tag in ("P7_FINDINGS", "P6_LEARNINGS", "P5_REFLECTIONS", "P4_RULES", "P3_SYMBOLS"):
            active = [s for s in active if s[0] != drop_tag]
            if _fits(active):
                return _join_active(active)

        # Si aún no cabe, recortar P2 fuertemente y conservar P1
        active = [("P1_HUNKS", self.hunks_text)]
        return _join_active(active)


class ContextBuilder:
    """Construye el contexto priorizado para la revisión de un archivo."""

    def __init__(
        self,
        repo_root: Path | str,
        rules: JudgmentRules | None = None,
        db_path: Path | str | None = None,
        max_tokens: int = 12000,
    ):
        self.repo_root = Path(repo_root)
        self.rules = rules or load_judgment_rules(self.repo_root)
        self.db_path = Path(db_path) if db_path else None
        self.max_tokens = max_tokens

    def _build_symbols_text(self, modified_syms: list[Any], file_path: str) -> str:
        sym_blocks: list[str] = [f"=== SÍMBOLOS MODIFICADOS Y LLAMADORES ({file_path}) ==="]
        if not modified_syms:
            sym_blocks.append("(No se detectaron funciones ni clases modificadas por AST)")
            return "\n".join(sym_blocks)

        for sym in modified_syms:
            sym_blocks.append(f"• {sym.kind} {sym.name} (L{sym.line_start}-L{sym.line_end})")
            sym_blocks.append(f"  Firma: {sym.signature}")
            if sym.docstring:
                sym_blocks.append(f"  Docstring: {sym.docstring.strip()}")

            callers = find_symbol_callers(sym.name, self.repo_root, target_file=file_path, max_callers=8)
            if callers:
                sym_blocks.append("  Llamadores en el repositorio:")
                sym_blocks.extend(f"    - {c.file_path}:{c.line_no}\n      {c.snippet.strip()}" for c in callers)
            else:
                sym_blocks.append("  Llamadores en el repositorio: (sin llamadores encontrados)")
        return "\n".join(sym_blocks)

    def _build_rules_text(self, file_path: str) -> str:
        rule_blocks: list[str] = [f"=== REGLAS E INSTRUCCIONES POR RUTA ({file_path}) ==="]
        path_instr = self.rules.get_instructions_for_path(file_path)
        rule_blocks.extend(f"• Regla: {instr}" for instr in path_instr)

        guidelines = self.rules.get_guidelines_for_path(file_path, repo_root=self.repo_root)
        rule_blocks.extend(f"• Guía de Arquitectura / Protocolo:\n{g}" for g in guidelines)
        return "\n".join(rule_blocks) if (path_instr or guidelines) else ""

    def _build_reflections_text(self, file_path: str, modified_syms: list[Any]) -> str:
        query_terms = [file_path, Path(file_path).name]
        query_terms.extend(sym.name for sym in modified_syms)
        parent = Path(file_path).parent.as_posix()
        if parent and parent != ".":
            query_terms.append(parent)

        reflections = query_relevant_reflections(self.db_path, query_terms=query_terms, limit=5)
        if not reflections:
            return ""

        ref_blocks: list[str] = [f"=== LECCIONES DE FALLOS PREVIAS RELEVANTES ({file_path}) ==="]
        ref_blocks.extend(
            f"• [{r.get('category', 'general')}] Intento: {r.get('context_intent', '')}\n"
            f"  Fallo: {r.get('failed_action', '')}\n"
            f"  Causa: {r.get('root_cause', '')}\n"
            f"  Solución: {r.get('corrective_fix', '')}"
            for r in reflections
        )
        return "\n".join(ref_blocks)

    def _build_findings_text(self, deterministic_findings: list[dict[str, Any]] | None, file_path: str) -> str:
        if not deterministic_findings:
            return ""
        finding_blocks: list[str] = [
            f"=== HALLAZGOS DETERMINISTAS EXISTENTES (YA REPORTADOS, NO REPETIR) ({file_path}) ==="
        ]
        finding_blocks.extend(
            f"• [{f.get('lens', 'Determinista')}] Línea {f.get('line', '?')}: {f.get('message', '')}"
            for f in deterministic_findings
        )
        return "\n".join(finding_blocks)

    def build_file_context(
        self,
        file_diff: FileDiff,
        post_content: str,
        deterministic_findings: list[dict[str, Any]] | None = None,
    ) -> FileContext:
        file_path = file_diff.path

        # 1. Hunks del diff con numeración nueva
        hunk_blocks: list[str] = [f"=== HUNKS DEL DIFF ({file_path}) ==="]
        for h in file_diff.hunks:
            hunk_blocks.append(f"@@ -{h.old_start},{h.old_count} +{h.new_start},{h.new_count} @@ {h.section}".strip())
            for ln in h.lines:
                if ln.new_no is not None:
                    hunk_blocks.append(f"L{ln.new_no} {ln.kind} {ln.text}")
                else:
                    hunk_blocks.append(f"      {ln.kind} {ln.text}")
        hunks_text = "\n".join(hunk_blocks)

        # 2. Archivo post-cambio (completo y windowed)
        lines = post_content.split("\n")
        full_lines = [f"=== ARCHIVO POST-CAMBIO COMPLETO ({file_path}) ==="]
        for idx, line in enumerate(lines, 1):
            full_lines.append(f"L{idx}: {line}")
        file_content_full = "\n".join(full_lines)

        windowed_text = _build_windowed_content(post_content, file_diff.hunks, window_size=60)
        file_content_windowed = f"=== ARCHIVO POST-CAMBIO VENTANAS ±60 LÍNEAS ({file_path}) ===\n{windowed_text}"

        # 3. Símbolos modificados y sus llamadores
        modified_syms = find_modified_symbols(post_content, file_diff.hunks)
        symbols_text = self._build_symbols_text(modified_syms, file_path)

        # 4. Reglas por ruta y guías de AGENTS.md / CLAUDE.md
        rules_text = self._build_rules_text(file_path)

        # 5. Lecciones de fallos relevantes
        reflections_text = self._build_reflections_text(file_path, modified_syms)

        # 6. Aprendizajes previos (placeholder para F6)
        learnings_text = ""

        # 7. Hallazgos deterministas ya reportados
        findings_text = self._build_findings_text(deterministic_findings, file_path)

        return FileContext(
            file_path=file_path,
            hunks_text=hunks_text,
            file_content_full=file_content_full,
            file_content_windowed=file_content_windowed,
            symbols_text=symbols_text,
            rules_text=rules_text,
            reflections_text=reflections_text,
            learnings_text=learnings_text,
            findings_text=findings_text,
            max_tokens=self.max_tokens,
        )
