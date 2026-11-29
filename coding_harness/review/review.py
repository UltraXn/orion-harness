"""Coordinador de revisión por archivo y caché incremental (§3, §5, §6.1, §6.2, §6.3, §6.4 de docs/judgment_day_ai_design.md).

Implementa:
- ReviewCache: persistencia SQLite en data/judgment_cache.db (timeout=30.0).
- ReviewPass: ejecución de revisión sobre el contexto de un archivo vía ReviewBackend,
  validación de esquema JSON, reintento único ante JSON inválido, anclaje determinista
  y verificación escéptica opcional.
- verify_skeptical: verificación escéptica de hallazgos critical/major (§6.2).
- deduplicate_and_rank_findings: deduplicación contra lentes deterministas, solapamientos,
  ranking ponderado (severidad * confianza) y topes por archivo y revisión (§6.3).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .anchor import ANCHORED, anchor_finding
from .backends import ReviewBackend
from .context import FileContext
from .diff import Hunk
from .schema import InvalidFindingError, ReviewFinding, finding_json_schema, validate_finding

SEVERITY_WEIGHTS: dict[str, float] = {
    "critical": 100.0,
    "major": 50.0,
    "minor": 20.0,
    "nit": 5.0,
}


async def verify_skeptical(
    finding: ReviewFinding,
    content: str,
    backend: ReviewBackend,
) -> bool:
    """Verificación escéptica (§6.2 de docs/judgment_day_ai_design.md).

    Los hallazgos critical y major pasan por una segunda llamada para intentar
    refutarlos con el código. Solo se publican los confirmed.
    Los minor y nit no requieren verificación escéptica y se confirman automáticamente.
    """
    if finding.severity.lower() not in ("critical", "major"):
        return True

    lines = content.split("\n")
    start = max(1, finding.line_start - 30)
    end = min(len(lines), finding.line_end + 30)
    snippet = "\n".join(f"L{i}: {lines[i - 1]}" for i in range(start, end + 1))

    # Sin código post-cambio no hay nada que juzgar: un "confirmed" sería a ciegas.
    if not content.strip():
        finding.verified = False
        return True

    # Goldfish: sala limpia. Solo la afirmación y el código; el body y la evidence del revisor
    # quedan fuera para que el verificador no herede su razonamiento (anclaje).
    prompt = (
        "Eres un verificador escéptico de código para el proyecto OrionXn.\n"
        "Otro revisor afirma que hay un defecto. No conoces su razonamiento: juzga solo con el código.\n"
        "Tu objetivo es intentar REFUTAR la afirmación.\n\n"
        f"Archivo: {finding.file} (líneas {finding.line_start}-{finding.line_end})\n"
        f"Severidad afirmada: {finding.severity} | Categoría: {finding.category}\n"
        f"Afirmación: {finding.title}\n\n"
        "Código post-cambio:\n"
        f"{snippet}\n\n"
        "Determina si el hallazgo es un falso positivo o un bug real e inevitable.\n"
        "Responde estrictamente en formato JSON con la siguiente estructura:\n"
        '{"status": "confirmed" | "refuted", "reason": "<motivo breve>"}'
    )

    try:
        raw_response = await backend.generate_review(prompt)
        raw_clean = raw_response.strip()
        if raw_clean.startswith("```"):
            parts = raw_clean.split("\n")
            if len(parts) >= 2 and parts[0].startswith("```") and parts[-1].strip() == "```":
                raw_clean = "\n".join(parts[1:-1]).strip()

        data = json.loads(raw_clean)
        if isinstance(data, dict):
            status = str(data.get("status", "")).strip().lower()
            if status == "confirmed":
                finding.verified = True
                return True
            elif status == "refuted":
                finding.verified = False
                return False
    except Exception:
        pass

    # Backend caído o respuesta ilegible: no es una refutación. Se conserva como no verificado
    # para no esconder justo los critical/major.
    finding.verified = False
    return True


def _finding_id(finding: ReviewFinding) -> str:
    """Id estable del hallazgo: el mismo comentario en otra revisión conserva su id (y su feedback)."""
    key = "|".join(
        str(v)
        for v in (finding.file, finding.line_start, finding.line_end, finding.category, finding.title, finding.evidence)
    )
    return "jd-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _normalize_path(p: str) -> str:
    return Path(p).as_posix().lower()


def _is_category_compatible(ai_category: str, det: dict[str, Any]) -> bool:
    """Verifica si la categoría del hallazgo IA es compatible con la lente determinista."""
    ai_cat = (ai_category or "").strip().lower()
    lens = str(det.get("lens") or "").strip().lower()
    source = str(det.get("source") or "").strip().lower()
    cat = str(det.get("category") or "").strip().lower()
    rule = str(det.get("rule") or "").strip().lower()

    # Determinista SecLens ("seclens" o source con "seclens") <-> categoría IA "security"
    is_seclens = "seclens" in lens or "seclens" in source or "seclens" in cat or "seclens" in rule
    if is_seclens:
        return ai_cat == "security"

    # Determinista HardwareLens ("hardwarelens" o source con "hardwarelens") <-> categoría IA "concurrency" o "performance"
    is_hardwarelens = (
        "hardwarelens" in lens or "hardwarelens" in source or "hardwarelens" in cat or "hardwarelens" in rule
    )
    if is_hardwarelens:
        return ai_cat in ("concurrency", "performance")

    # IntegrityLens (py_compile, UTF-8 en terminal) <-> categoría IA "bug"
    if any("integritylens" in field for field in (lens, source, cat, rule)):
        return ai_cat == "bug"

    return False


def _get_det_line(det: dict[str, Any]) -> int | None:
    raw = det.get("line_start") or det.get("line") or det.get("lineno")
    if raw is None:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except (ValueError, TypeError):
        return None


def _matches_det_file(norm_finding_file: str, det: dict[str, Any]) -> bool:
    det_file_raw = det.get("file") or det.get("path")
    if not det_file_raw:
        return False
    norm_det_file = _normalize_path(str(det_file_raw))
    return (
        norm_finding_file == norm_det_file
        or norm_finding_file.endswith(norm_det_file)
        or norm_det_file.endswith(norm_finding_file)
    )


def _is_deterministic_duplicate(
    finding: ReviewFinding,
    deterministic_findings: list[dict[str, Any]],
) -> bool:
    """Verifica si el hallazgo ya fue detectado por una lente determinista compatible (§6.3)."""
    if finding.line_start is None or finding.line_start <= 0:
        return False
    norm_finding_file = _normalize_path(finding.file)
    for det in deterministic_findings:
        if not _matches_det_file(norm_finding_file, det):
            continue
        if not _is_category_compatible(finding.category, det):
            continue
        d_line = _get_det_line(det)
        if d_line is not None and finding.line_start - 3 <= d_line <= finding.line_end + 3:
            return True
    return False


def deduplicate_and_rank_findings(
    findings: list[ReviewFinding],
    deterministic_findings: list[dict[str, Any]] | None = None,
    max_per_file: int = 6,
    max_per_review: int = 25,
) -> list[ReviewFinding]:
    """Deduplicación, ranking ponderado y topes (§6.3 de docs/judgment_day_ai_design.md).

    1. Filtra hallazgos que coincidan con lentes deterministas.
    2. Calcula puntuación = severity_weight * confidence.
    3. Ordena por puntuación descendente.
    4. Fusiona/descarta hallazgos solapados en el mismo archivo con la misma categoría.
    5. Aplica topes de max_per_file (por archivo) y max_per_review (global).
    """
    if not findings:
        return []

    # 1. Deduplicación contra lentes deterministas
    det_list = deterministic_findings or []
    non_det_findings: list[ReviewFinding] = [f for f in findings if not _is_deterministic_duplicate(f, det_list)]

    # 2. Puntuación y ordenación descendente
    def _finding_score(f: ReviewFinding) -> float:
        weight = SEVERITY_WEIGHTS.get(f.severity.lower(), 10.0)
        return weight * f.confidence

    candidates = sorted(non_det_findings, key=lambda f: (_finding_score(f), f.confidence), reverse=True)

    # 3. Fusión/descarte de solapados y control de topes
    accepted: list[ReviewFinding] = []
    file_counts: dict[str, int] = {}

    for cand in candidates:
        if len(accepted) >= max_per_review:
            break

        cand_file = cand.file
        current_file_count = file_counts.get(cand_file, 0)
        if current_file_count >= max_per_file:
            continue

        # Comprobar solapamiento con hallazgos ya aceptados del mismo archivo y misma categoría
        overlaps = False
        for acc in accepted:
            if (
                acc.file == cand_file
                and acc.category == cand.category
                and max(acc.line_start, cand.line_start) <= min(acc.line_end, cand.line_end)
            ):
                overlaps = True
                break

        if overlaps:
            continue

        accepted.append(cand)
        file_counts[cand_file] = current_file_count + 1

    return accepted


class ReviewCache:
    """Caché incremental de revisiones en SQLite (data/judgment_cache.db)."""

    def __init__(self, db_path: Path | str | None = None):
        if db_path is None:
            self.db_path = Path("data/judgment_cache.db")
        elif isinstance(db_path, str) and db_path == ":memory:":
            self.db_path = db_path
        else:
            self.db_path = Path(db_path)

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if not hasattr(self, "_mem_conn") or self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", timeout=30.0)
            return self._mem_conn

        assert isinstance(self.db_path, Path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        with contextlib.suppress(Exception):
            conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS review_cache (
                cache_key TEXT PRIMARY KEY,
                file_path TEXT,
                findings_json TEXT,
                model TEXT,
                prompt_version TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        if self.db_path != ":memory:":
            conn.close()

    def compute_key(
        self,
        file_path: str,
        hunks_text: str,
        context_text: str,
        model: str,
        prompt_version: str,
    ) -> str:
        """Calcula el hash SHA-256 de los hunks y contexto para indexar la caché."""
        raw = f"{file_path}|{hunks_text}|{context_text}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{digest}:{prompt_version}:{model}"

    def get(self, cache_key: str) -> list[ReviewFinding] | None:
        """Recupera los hallazgos en caché si existe la clave."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("SELECT findings_json FROM review_cache WHERE cache_key = ?", (cache_key,))
        row = cur.fetchone()
        if self.db_path != ":memory:":
            conn.close()

        if not row:
            return None

        try:
            items = json.loads(row[0])
            return [validate_finding(item) for item in items]
        except Exception:
            return None

    def set(
        self,
        cache_key: str,
        file_path: str,
        findings: list[ReviewFinding],
        model: str,
        prompt_version: str,
    ) -> None:
        """Almacena los hallazgos validados en la base de datos de caché."""
        payload = json.dumps([f.to_dict() for f in findings], ensure_ascii=False)
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO review_cache (cache_key, file_path, findings_json, model, prompt_version)
            VALUES (?, ?, ?, ?, ?)
        """,
            (cache_key, file_path, payload, model, prompt_version),
        )
        conn.commit()
        if self.db_path != ":memory:":
            conn.close()


def _strip_markdown_fences(text: str) -> str:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return raw


def _extract_json_items(parsed: Any) -> list[Any] | None:
    if isinstance(parsed, dict):
        if "findings" in parsed and isinstance(parsed["findings"], list):
            return parsed["findings"]
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    return None


class ReviewPass:
    """Ejecuta la revisión de un archivo con backend, reintentos y caché."""

    def __init__(
        self,
        backend: ReviewBackend,
        cache: ReviewCache | None = None,
        prompt_version: str = "v1",
        model_id: str = "omniroute",
        verify_skeptical: bool = False,
        verifier_backend: ReviewBackend | None = None,
    ):
        self.backend = backend
        self.cache = cache
        self.prompt_version = prompt_version
        self.model_id = model_id
        self.verify_skeptical = verify_skeptical
        # Goldfish: idealmente otro modelo que el revisor (Elephant); por defecto, el mismo backend.
        self.verifier_backend = verifier_backend or backend

    def _parse_and_validate(self, text: str) -> tuple[list[ReviewFinding], list[str]]:
        """Extrae y valida hallazgos JSON, limpiando bloques markdown si existen."""
        raw_clean = _strip_markdown_fences(text)
        try:
            parsed = json.loads(raw_clean)
        except json.JSONDecodeError as jde:
            return [], [f"JSONDecodeError: {jde}"]

        items = _extract_json_items(parsed)
        if items is None:
            return [], ["La respuesta JSON debe ser una lista de comentarios."]

        findings: list[ReviewFinding] = []
        errors: list[str] = []

        for item in items:
            if isinstance(item, dict):
                # `id` y `source` los pone el sistema: el id del LLM no es único entre revisiones.
                item = {**item, "id": item.get("id") or "jd-pending", "source": item.get("source") or "llm"}
            try:
                finding = validate_finding(item)
            except InvalidFindingError as ife:
                errors.extend(ife.errors)
                continue
            finding.id = _finding_id(finding)
            findings.append(finding)

        return findings, errors

    async def review_file(
        self,
        file_context: FileContext,
        hunks: Iterable[Hunk],
        content: str,
        modified_symbols: Iterable[Any] | None = None,
        verify_skeptical_findings: bool | None = None,
    ) -> list[ReviewFinding]:
        """Revisa un archivo completo delegando en el backend con caché, anclaje y verificación."""
        context_rendered = file_context.render()

        # 1. Comprobación en caché incremental
        cache_key: str | None = None
        if self.cache is not None:
            cache_key = self.cache.compute_key(
                file_path=file_context.file_path,
                hunks_text=file_context.hunks_text,
                context_text=context_rendered,
                model=self.model_id,
                prompt_version=self.prompt_version,
            )
            cached_findings = self.cache.get(cache_key)
            if cached_findings is not None:
                return cached_findings

        schema = finding_json_schema()

        # 2. Generar prompt estructurado (el backend puede ignorar `schema`, así que va también en el texto)
        prompt = (
            "Eres un revisor de código senior para el proyecto OrionXn.\n"
            "Analiza el contexto estructurado del archivo adjunto y emite tus hallazgos estrictamente "
            "en formato JSON como una lista de objetos que cumplan este JSON Schema "
            "(`id` y `source` los completa el sistema; puedes omitirlos):\n"
            f"{json.dumps(schema, ensure_ascii=False)}\n"
            "`evidence` debe ser texto literal del archivo post-cambio, sin el prefijo `L120:` ni `+`.\n"
            "Si el código no tiene defectos reales de severidad critical, major o minor, devuelve '[]'.\n\n"
            f"{context_rendered}"
        )

        # 3. Llamada al backend
        raw_response = await self.backend.generate_review(prompt, schema=schema)
        findings, errors = self._parse_and_validate(raw_response)

        # 4. Reintento único si hubo errores y no se obtuvo ningún hallazgo válido. El backend no guarda
        #    historial: el reintento repite el prompt completo (con el contexto) más los errores.
        if errors and not findings:
            retry_prompt = (
                f"{prompt}\n\n"
                "Tu respuesta anterior no cumplió el esquema:\n"
                + "\n".join(f"- {err}" for err in errors)
                + "\n\nDevuelve solo la lista JSON corregida."
            )
            retry_raw = await self.backend.generate_review(retry_prompt, schema=schema)
            findings, errors = self._parse_and_validate(retry_raw)
        parsed_ok = not (errors and not findings)

        # 5. Anclaje determinista (§6.1)
        anchored_findings: list[ReviewFinding] = []
        for finding in findings:
            status = anchor_finding(finding, content, hunks, modified_symbols=modified_symbols)
            if status == ANCHORED:
                anchored_findings.append(finding)

        # 6. Verificación escéptica opcional (§6.2)
        should_verify = self.verify_skeptical if verify_skeptical_findings is None else verify_skeptical_findings
        if should_verify:
            verified_findings: list[ReviewFinding] = []
            for finding in anchored_findings:
                is_valid = await verify_skeptical(finding, content, self.verifier_backend)
                if is_valid:
                    verified_findings.append(finding)
            anchored_findings = verified_findings

        # 7. Almacenar en caché solo un resultado sano: ni una respuesta inválida ni un critical/major que
        #    quedó sin verificar porque el backend falló (se volvería "limpio" o "no verificado" para siempre).
        unverified_high = should_verify and any(
            not f.verified for f in anchored_findings if f.severity in ("critical", "major")
        )
        if self.cache is not None and cache_key is not None and parsed_ok and not unverified_high:
            self.cache.set(
                cache_key=cache_key,
                file_path=file_context.file_path,
                findings=anchored_findings,
                model=self.model_id,
                prompt_version=self.prompt_version,
            )

        return anchored_findings
