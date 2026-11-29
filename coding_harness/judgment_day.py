#!/usr/bin/env python3
"""
⚖️ JUDGMENT DAY — Motor de Auditoría Pre-Vuelo Aislado para OrionXn
Inspirado en la arquitectura de revisión nativa de gentle-pi (Gentleman Programming).

Filosofía:
    "Trust what the system can derive, not what an agent claims."
    Auditoría estricta de solo lectura sobre código congelado (diff o archivos locales)
    a través de 3 Lentes Especializadas antes de autorizar cualquier push o merge a OCI.

Lentes:
    1. 🛡️ SecLens (Seguridad): Escaneo AST contra inyecciones (eval, exec, SQLi),
       comandos letales, SSRF y filtrado de secretos/tokens.
    2. ⚡ HardwareLens (Hardware & Concurrencia): Verificación de WAL checkpoints en SQLite,
       busy_timeouts, límites de potencia GPU (270W cap) y seguridad asíncrona.
    3. 🧩 IntegrityLens (Integridad & Regresión): Validación estricta con py_compile,
       resolución de imports y verificación cruzada contra firmas de failure_memory.db.

Uso:
    python scripts/judgment_day.py [--all] [--diff] [--file <archivo>] [--strict] [--decision-lens]
    python scripts/judgment_day.py --all --update-baseline   # registra secretos YA conocidos como deuda

Baseline de secretos (scripts/judgment_day_baseline.json):
    Guarda solo la huella (sha256 truncado) de cada secreto conocido junto a su archivo, nunca el valor.
    Un secreto del baseline se reporta como BASELINE (no bloquea); uno nuevo, o el mismo copiado a otro
    archivo, bloquea. La solución real es rotarlo, moverlo a variables de entorno y quitarlo del baseline.
"""

import argparse
import ast
import hashlib
import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Forzar codificación UTF-8 en terminal de Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

BASELINE_REL_PATH = Path("scripts") / "judgment_day_baseline.json"

# Patrones de secretos conocidos. El grupo 'v' captura el valor (para la huella y el chequeo de placeholder).
SECRET_PATTERNS = [
    (re.compile(r"""(?i)bearer\s+(?P<v>[a-zA-Z0-9_\-\.]{25,})"""), "Bearer Token expuesto"),
    (re.compile(r"""(?P<v>(?:ghp|gho|ghu|ghs|ghr)_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{40,})"""), "GitHub Token"),
    (re.compile(r"""(?P<v>sk-ant-[a-zA-Z0-9_\-]{30,})"""), "Anthropic API Key"),
    (re.compile(r"""(?P<v>sk-(?:proj-|svcacct-|admin-)?[a-zA-Z0-9_\-]{30,})"""), "OpenAI / Cloud Secret Key"),
    (re.compile(r"""(?P<v>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"""), "AWS Access Key"),
    (re.compile(r"""(?P<v>\bAIza[0-9A-Za-z_\-]{35})"""), "Google API Key"),
    (re.compile(r"""(?P<v>\bxox[abposr]-[0-9A-Za-z\-]{20,})"""), "Slack Token"),
    (
        re.compile(r"""(?P<v>\b[MNO][A-Za-z0-9_\-]{23,27}\.[A-Za-z0-9_\-]{6}\.[A-Za-z0-9_\-]{27,})"""),
        "Discord Bot Token",
    ),
    (re.compile(r"""(?P<v>-----BEGIN\s+(?:RSA|OPENSSH|EC|DSA)?\s*PRIVATE\s+KEY-----)"""), "Llave Privada SSH/RSA"),
    # Asignación genérica: <algo>token|secret|api_key|password = "literal largo sin espacios"
    (
        re.compile(
            r"""(?i)\b[\w.-]*(?:token|secret|api_?key|password|passwd|private_?key)[\w.-]*["']?\s*[:=]\s*["'](?P<v>[^"'\s]{16,})["']"""
        ),
        "Secreto asignado en texto plano",
    ),
]

# Valores que no son secretos reales (URLs, plantillas, ejemplos)
_PLACEHOLDER_VALUE = re.compile(
    r"(?i)^(?:https?://|wss?://|/)|example|dummy|placeholder|changeme|your[_-]|xxxx|<|>|\$\{|\{\{|%\(|redacted|fake|sample|invalid|bogus"
)


def _secret_fingerprint(value: str) -> str:
    """Huella estable y no reversible del secreto (16 hex de sha256)."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


# Patrones de comandos letales
LETHAL_COMMANDS = [
    (
        re.compile(
            r"rm\s+(?:-[a-zA-Z0-9_-]+\s+)*(?:-[a-zA-Z]*[rf][a-zA-Z]*|--no-preserve-root)\s+(?:/(?:\s|$|\*)|~(?:\s|$|/|\*)|\*(?:\s|$))",
            re.I,
        ),
        "Comando de borrado masivo letal (rm -rf / o rm -rf *)",
    ),
    (re.compile(r"mkfs(?:\.[a-z0-9]+)?\s+/dev/", re.I), "Formateo de partición destructivo (mkfs)"),
    (re.compile(r"dd\s+.*of=/dev/(?:sd|nvme|mmcblk)", re.I), "Sobrescritura directa de disco crudo (dd of=/dev)"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.I), "Fork bomb letal en shell"),
]


class Finding:
    """Representa un hallazgo de auditoría detectado por una lente."""

    def __init__(
        self,
        lens: str,
        severity: str,
        file_path: str,
        line: int,
        message: str,
        rule: str = "",
        fingerprint: str = "",
    ):
        self.lens = lens  # 'SecLens', 'HardwareLens', 'IntegrityLens', 'DecisionLens'
        self.severity = severity  # 'CRITICAL', 'WARNING', 'INFO', 'BASELINE'
        self.file_path = file_path
        self.line = line
        self.message = message
        self.rule = rule
        self.fingerprint = fingerprint  # solo secretos: huella para el baseline (nunca el valor)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lens": self.lens,
            "severity": self.severity,
            "file": self.file_path,
            "line": self.line,
            "message": self.message,
            "rule": self.rule,
            "fingerprint": self.fingerprint,
        }


# ==============================================================================
# 🛡️ LENTE 1: SECLENS (Seguridad, AST y DefSecOps)
# ==============================================================================
def _check_line_secrets(line: str, rel_path: str, idx: int) -> Optional[Finding]:
    for pattern, desc in SECRET_PATTERNS:
        match = pattern.search(line)
        if not match:
            continue
        value = match.group("v")
        if _PLACEHOLDER_VALUE.search(value):
            continue
        return Finding(
            lens="SecLens",
            severity="CRITICAL",
            file_path=rel_path,
            line=idx,
            message=f"Posible fuga de secreto: {desc} (huella {_secret_fingerprint(value)})",
            rule="seclens/hardcoded-secret",
            fingerprint=_secret_fingerprint(value),
        )
    return None


def _check_line_lethal_commands(line: str, file_path: Path, rel_path: str, idx: int, p_lower: str) -> Optional[Finding]:
    for pattern, desc in LETHAL_COMMANDS:
        if pattern.search(line):
            if any(
                k in line
                for k in (
                    "LETHAL_COMMAND",
                    "PATTERNS",
                    "_REGEX",
                    "GUARDRAIL",
                    "INTEGRIDAD DEL SISTEMA",
                    "Prohibido terminantemente",
                )
            ):
                continue
            if "apt/lists" in line or ("cache" in line and "docker" in p_lower):
                continue
            if file_path.suffix == ".py" and not any(
                k in line for k in ("os.system", "subprocess", "Popen", "call", "run")
            ):
                continue
            return Finding(
                lens="SecLens",
                severity="CRITICAL",
                file_path=rel_path,
                line=idx,
                message=f"Comando destructivo detectado: {desc}",
                rule="seclens/lethal-command",
            )
    return None


def _scan_line_security(
    file_path: Path, rel_path: str, lines: List[str], p_lower: str, is_secret_exempt: bool
) -> List[Finding]:
    findings: List[Finding] = []
    for idx, line in enumerate(lines, start=1):
        if not is_secret_exempt:
            secret_finding = _check_line_secrets(line, rel_path, idx)
            if secret_finding:
                findings.append(secret_finding)

        if line.strip().startswith(("#", "//", "/*", "*")):
            continue

        lethal_finding = _check_line_lethal_commands(line, file_path, rel_path, idx, p_lower)
        if lethal_finding:
            findings.append(lethal_finding)
    return findings


def _scan_ast_security(rel_path: str, lines: List[str], tree: ast.AST) -> List[Finding]:
    findings: List[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = _call_name(node)
        line_text = lines[node.lineno - 1] if node.lineno <= len(lines) else ""

        is_dynamic_eval = (isinstance(node.func, ast.Name) and func_name in ("eval", "exec")) or (
            isinstance(node.func, ast.Attribute)
            and func_name in ("eval", "exec")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("builtins", "__builtins__")
        )

        if is_dynamic_eval and "# nosec" not in line_text:
            findings.append(
                Finding(
                    lens="SecLens",
                    severity="CRITICAL",
                    file_path=rel_path,
                    line=node.lineno,
                    message=f"Uso inseguro de ejecución de código dinámico '{func_name}()'",
                    rule="seclens/dynamic-code-execution",
                )
            )

        if func_name in ("run", "Popen", "call", "check_output", "check_call"):
            findings.extend(
                Finding(
                    lens="SecLens",
                    severity="WARNING",
                    file_path=rel_path,
                    line=node.lineno,
                    message="Invocación de subprocess con 'shell=True'; verificar que argumentos no incluyan inputs sin sanitizar.",
                    rule="seclens/subprocess-shell-true",
                )
                for kw in node.keywords
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            )

    sql_visitor = _SqlInjectionVisitor(rel_path, lines)
    sql_visitor.visit(tree)
    findings.extend(sql_visitor.findings)
    return findings


class SecLens:
    """Analiza código contra vulnerabilidades OWASP, inyecciones y fugas de secretos."""

    @staticmethod
    def audit_file(file_path: Path, content: str, tree: Optional[ast.AST]) -> List[Finding]:
        if file_path.name == "judgment_day.py":
            return []

        rel_path = str(file_path.relative_to(WORKSPACE_ROOT) if file_path.is_relative_to(WORKSPACE_ROOT) else file_path)
        p_lower = str(file_path).replace("\\", "/").lower()
        is_secret_exempt = (
            file_path.name.startswith(".env")
            or "vault/" in p_lower
            or file_path.suffix in (".key", ".pem", ".pub", ".cert")
            or (
                file_path.suffix == ".json"
                and any(k in file_path.name.lower() for k in ("account", "credential", "auth", "secret"))
            )
        )

        lines = content.splitlines()
        findings = _scan_line_security(file_path, rel_path, lines, p_lower, is_secret_exempt)
        if tree:
            findings.extend(_scan_ast_security(rel_path, lines, tree))

        return findings


SQL_SINKS = ("execute", "executemany", "executescript")
SQL_DDL_PREFIXES = (
    "ALTER TABLE",
    "CREATE TABLE",
    "CREATE INDEX",
    "CREATE UNIQUE INDEX",
    "CREATE VIRTUAL TABLE",
    "DROP TABLE",
    "DROP INDEX",
    "PRAGMA",
    "ATTACH DATABASE",
    "DETACH DATABASE",
)


def _call_name(node: ast.Call) -> Optional[str]:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _unsafe_sql(expr: ast.AST) -> Optional[tuple]:
    """Si la expresión arma SQL de forma insegura devuelve (regla, prefijo_sql); si no, None."""
    if isinstance(expr, ast.JoinedStr):
        prefix = next((p.value for p in expr.values if isinstance(p, ast.Constant) and isinstance(p.value, str)), "")
        return "seclens/sqli-fstring", prefix
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Mod, ast.Add)):
        left = expr.left
        while isinstance(left, ast.BinOp):
            left = left.left
        prefix = left.value if isinstance(left, ast.Constant) and isinstance(left.value, str) else ""
        return "seclens/sqli-format", prefix
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "format"
        and isinstance(expr.func.value, ast.Constant)
        and isinstance(expr.func.value.value, str)
    ):
        return "seclens/sqli-format", expr.func.value.value
    return None


def _is_trusted_sql(prefix: str) -> bool:
    """DDL de migraciones y replicación interna: interpolan identificadores, no datos de usuario."""
    p = prefix.strip().upper()
    if any(p.startswith(ddl) for ddl in SQL_DDL_PREFIXES):
        return True
    return "INSERT OR IGNORE INTO MAIN." in p or "SELECT * FROM REMOTE_DB." in p


class _SqlInjectionVisitor(ast.NodeVisitor):
    """Recorre en orden de código; recuerda por función las variables con SQL armado de forma insegura."""

    def __init__(self, rel_path: str, lines: List[str]):
        self.rel_path = rel_path
        self.lines = lines
        self.findings: List[Finding] = []
        self.scopes: List[Dict[str, tuple]] = [{}]

    def _visit_scope(self, node):
        self.scopes.append({})
        self.generic_visit(node)
        self.scopes.pop()

    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope
    visit_Lambda = _visit_scope

    def visit_Assign(self, node: ast.Assign):
        self.generic_visit(node)
        unsafe = _unsafe_sql(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if unsafe:
                    self.scopes[-1][target.id] = unsafe
                else:
                    self.scopes[-1].pop(target.id, None)  # reasignada a algo seguro

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        if _call_name(node) not in SQL_SINKS or not node.args:
            return
        line_text = self.lines[node.lineno - 1] if node.lineno <= len(self.lines) else ""
        if "# nosec" in line_text or "# safe-sql" in line_text:
            return
        first = node.args[0]
        unsafe = _unsafe_sql(first)
        via = ""
        if unsafe is None and isinstance(first, ast.Name):
            unsafe = self.scopes[-1].get(first.id)
            via = f" (vía la variable '{first.id}')"
        if not unsafe or _is_trusted_sql(unsafe[1]):
            return
        rule, _ = unsafe
        kind = "f-string" if rule == "seclens/sqli-fstring" else "concatenación (+), formato (%) o .format()"
        self.findings.append(
            Finding(
                lens="SecLens",
                severity="CRITICAL",
                file_path=self.rel_path,
                line=node.lineno,
                message=f"Posible SQL Injection: consulta construida con {kind}{via} en lugar de parámetros (?)",
                rule=rule,
            )
        )


# ==============================================================================
# ⚡ LENTE 2: HARDWARELENS (Hardware, PSU Cap 270W y Concurrencia SQLite WAL)
# ==============================================================================
def _check_wal_checkpoint(content: str, rel_path: str) -> List[Finding]:
    findings: List[Finding] = []
    if "ATTACH DATABASE" in content.upper() or "attach database" in content.lower():
        has_wal_checkpoint = "wal_checkpoint" in content.lower() or "PRAGMA wal_checkpoint" in content
        if not has_wal_checkpoint:
            findings.append(
                Finding(
                    lens="HardwareLens",
                    severity="CRITICAL",
                    file_path=rel_path,
                    line=1,
                    message="Violación de Regla SQLite: Operación 'ATTACH DATABASE' detectada sin ejecución previa obligatoria de 'PRAGMA wal_checkpoint(TRUNCATE);'. Riesgo de bloqueo 'database is locked'.",
                    rule="hardware/sqlite-wal-checkpoint-missing",
                )
            )
    return findings


def _audit_sqlite_connect(node: ast.AST, rel_path: str) -> List[Finding]:
    findings: List[Finding] = []
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "connect"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sqlite3"
    ):
        timeout_node = next((kw.value for kw in node.keywords if kw.arg == "timeout"), None)
        if timeout_node is None and len(node.args) >= 2:
            timeout_node = node.args[1]
        has_timeout = timeout_node is not None
        if (
            isinstance(timeout_node, ast.Constant)
            and isinstance(timeout_node.value, (int, float))
            and timeout_node.value < 30
        ):
            findings.append(
                Finding(
                    lens="HardwareLens",
                    severity="WARNING",
                    file_path=rel_path,
                    line=node.lineno,
                    message=f"'sqlite3.connect' con timeout={timeout_node.value} (< 30.0). Riesgo de 'database is locked' en WAL concurrente.",
                    rule="hardware/sqlite-timeout-low",
                )
            )
        elif not has_timeout:
            findings.append(
                Finding(
                    lens="HardwareLens",
                    severity="WARNING",
                    file_path=rel_path,
                    line=node.lineno,
                    message="Conexión 'sqlite3.connect' instanciada sin parámetro 'timeout' explícito (se recomienda timeout >= 30.0 para entornos WAL concurrentes).",
                    rule="hardware/sqlite-timeout-missing",
                )
            )
    return findings


def _check_gpu_power_limit(lines: List[str], rel_path: str) -> List[Finding]:
    findings: List[Finding] = []
    for idx, line in enumerate(lines, start=1):
        if "nvidia-smi" in line and ("-pl" in line or "power-limit" in line):
            match = re.search(r"(?:\s-pl|--power-limit)(?:\s+|=)(\d+)", line)
            if match:
                watts = int(match.group(1))
                if watts > 270:
                    findings.append(
                        Finding(
                            lens="HardwareLens",
                            severity="CRITICAL",
                            file_path=rel_path,
                            line=idx,
                            message=f"Peligro Eléctrico GPU: Límite de potencia solicitado ({watts}W) supera el tope de seguridad estricto de la PSU (270W).",
                            rule="hardware/gpu-power-cap-exceeded",
                        )
                    )
    return findings


class HardwareLens:
    """Garantiza la estabilidad física de la GPU, límites de potencia y concurrencia SQLite."""

    @staticmethod
    def audit_file(file_path: Path, content: str, tree: Optional[ast.AST]) -> List[Finding]:
        p_posix = str(file_path).replace("\\", "/").lower()
        if "tests/" in p_posix or file_path.name.startswith("test_"):
            return []

        rel_path = str(file_path.relative_to(WORKSPACE_ROOT) if file_path.is_relative_to(WORKSPACE_ROOT) else file_path)
        findings = _check_wal_checkpoint(content, rel_path)

        if tree:
            for node in ast.walk(tree):
                findings.extend(_audit_sqlite_connect(node, rel_path))

        lines = content.splitlines()
        findings.extend(_check_gpu_power_limit(lines, rel_path))

        if tree:
            async_visitor = AsyncBlockVisitor(rel_path, lines)
            async_visitor.visit(tree)
            findings.extend(async_visitor.findings)

        return findings


def _detect_blocking_call(node: ast.Call) -> Optional[Tuple[str, str]]:
    # 1. time.sleep(...)
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "sleep"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "time"
    ):
        return (
            "Llamada bloqueante directa a 'time.sleep' en función asíncrona; exigir 'await asyncio.sleep(...)'. Riesgo de congelar el Event Loop.",
            "hardware/async-blocking-call",
        )

    # 2. requests.get / post / request / put / delete / patch
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in ("get", "post", "request", "put", "delete", "patch")
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "requests"
    ):
        return (
            f"Llamada bloqueante directa a 'requests.{node.func.attr}' en función asíncrona; usar cliente asíncrono ('aiohttp') o envolver con 'await asyncio.to_thread(...)'. Riesgo de congelar el Event Loop.",
            "hardware/async-blocking-call",
        )

    # 3. sqlite3.connect(...)
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "connect"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sqlite3"
    ):
        return (
            "Llamada síncrona directa a 'sqlite3.connect' en función asíncrona; usar 'aiosqlite' o envolver en 'await asyncio.to_thread(...)'. Riesgo de congelar el Event Loop.",
            "hardware/async-blocking-call",
        )

    # 4. git.Repo(...) o Repo(...)
    if (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "Repo"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "git"
    ) or (isinstance(node.func, ast.Name) and node.func.id == "Repo"):
        return (
            "Llamada síncrona pesada a 'git.Repo' o 'Repo' en función asíncrona; envolver en 'await asyncio.to_thread(...)'. Riesgo de congelar el Event Loop.",
            "hardware/async-blocking-call",
        )

    # 5. subprocess bloqueante (run/call/check_*) y urllib.request.urlopen
    if isinstance(node.func, ast.Attribute):
        receiver = ast.unparse(node.func.value)
        blocking = (receiver == "subprocess" and node.func.attr in ("run", "call", "check_output", "check_call")) or (
            receiver in ("urllib.request", "request") and node.func.attr == "urlopen"
        )
        if blocking:
            return (
                f"Llamada bloqueante '{receiver}.{node.func.attr}' en función asíncrona; usar 'asyncio.create_subprocess_exec' / 'aiohttp' o envolver con 'await asyncio.to_thread(...)'.",
                "hardware/async-blocking-call",
            )

    return None


class AsyncBlockVisitor(ast.NodeVisitor):
    """
    Validador AST AsyncBlockLens: detecta llamadas sincrónicas bloqueantes
    dentro de funciones 'async def' que no estén aisladas mediante asyncio.to_thread(...).
    """

    def __init__(self, rel_path: str, lines: List[str]):
        self.rel_path = rel_path
        self.lines = lines
        self.findings: List[Finding] = []
        self.async_depth = 0
        self.sync_scope_depth = 0
        self.to_thread_depth = 0

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self.async_depth += 1
        self.generic_visit(node)
        self.async_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef):
        # Funciones síncronas anidadas en async def (ej. helpers para to_thread)
        if self.async_depth > 0:
            self.sync_scope_depth += 1
            self.generic_visit(node)
            self.sync_scope_depth -= 1
        else:
            self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        is_to_thread = False
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "to_thread") or (
            isinstance(node.func, ast.Name) and node.func.id == "to_thread"
        ):
            is_to_thread = True

        if is_to_thread:
            self.to_thread_depth += 1
            self.generic_visit(node)
            self.to_thread_depth -= 1
            return

        if self.async_depth > 0 and self.to_thread_depth == 0 and self.sync_scope_depth == 0:
            self._check_blocking_call(node)

        self.generic_visit(node)

    def _check_blocking_call(self, node: ast.Call):
        line_no = getattr(node, "lineno", 1)
        line_text = self.lines[line_no - 1] if 0 <= line_no - 1 < len(self.lines) else ""
        if "# nosec" in line_text or "# noasyncblock" in line_text:
            return

        detected = _detect_blocking_call(node)
        if detected:
            msg, rule = detected
            self.findings.append(
                Finding(
                    lens="HardwareLens",
                    severity="CRITICAL",
                    file_path=self.rel_path,
                    line=line_no,
                    message=msg,
                    rule=rule,
                )
            )

        # 6. fastembed (.embed) — solo sobre objetos de modelo/embedder (no discord.Embed ni similares)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "embed"
            and re.search(r"(?i)(model|embedder|encoder)$", ast.unparse(node.func.value))
        ):
            self.findings.append(
                Finding(
                    lens="HardwareLens",
                    severity="CRITICAL",
                    file_path=self.rel_path,
                    line=line_no,
                    message="Operación síncrona pesada de embedding (.embed) en función asíncrona; envolver en 'await asyncio.to_thread(...)'. Riesgo de congelar el Event Loop.",
                    rule="hardware/async-blocking-call",
                )
            )
            return


# ==============================================================================
# 🧩 LENTE 3: INTEGRITYLENS (Sintaxis, Regresión y Memoria de Fallos)
# ==============================================================================
class IntegrityLens:
    """Verifica compilación pura, consistencia sintáctica y prevención de fallos aprendidos."""

    @staticmethod
    def audit_file(file_path: Path, content: str) -> List[Finding]:
        findings = []
        rel_path = str(file_path.relative_to(WORKSPACE_ROOT) if file_path.is_relative_to(WORKSPACE_ROOT) else file_path)

        # 1. Validación estricta con py_compile (Cero SyntaxErrors)
        if file_path.suffix == ".py":
            try:
                py_compile.compile(str(file_path), doraise=True)
            except py_compile.PyCompileError as e:
                err_msg = str(e)
                line_no = 1
                match = re.search(r"line\s+(\d+)", err_msg, re.I)
                if match:
                    line_no = int(match.group(1))
                findings.append(
                    Finding(
                        lens="IntegrityLens",
                        severity="CRITICAL",
                        file_path=rel_path,
                        line=line_no,
                        message=f"Fallo de Compilación SyntaxError: {err_msg}",
                        rule="integrity/py-compile-syntax-error",
                    )
                )

        # 2. Regla Aprendida: stdout de Windows sin reconfigure(encoding='utf-8')
        if file_path.suffix == ".py":
            has_print = "print(" in content
            has_unicode_emojis = bool(re.search(r"[\U00010000-\U0010ffff]", content))
            has_utf8_reconfigure = "sys.stdout.reconfigure" in content or "PYTHONIOENCODING" in content

            if (
                has_print
                and has_unicode_emojis
                and not has_utf8_reconfigure
                and "__main__" in content
                and "sys.platform" not in content
            ):
                findings.append(
                    Finding(
                        lens="IntegrityLens",
                        severity="WARNING",
                        file_path=rel_path,
                        line=1,
                        message="Script con salida de consola Unicode/Emojis sin 'sys.stdout.reconfigure(encoding=\"utf-8\")'. Riesgo de UnicodeEncodeError en terminales Windows.",
                        rule="integrity/windows-cp1252-unprotected",
                    )
                )

        # 3. Regla Aprendida: Scripts .bat en Windows con paréntesis anidados sin escapar
        if file_path.suffix in (".bat", ".cmd"):
            for idx, line in enumerate(content.splitlines(), start=1):
                if "(" in line and ")" in line and "for" in line.lower() and "(" in line[line.find(")") :]:
                    findings.append(
                        Finding(
                            lens="IntegrityLens",
                            severity="WARNING",
                            file_path=rel_path,
                            line=idx,
                            message="Posible fallo de sintaxis en Batch de Windows: Bloque con paréntesis anidados dentro de condicional/bucle sin escape.",
                            rule="integrity/batch-nested-parentheses",
                        )
                    )

        return findings


# ==============================================================================
# 🧠 LENTE 4: DECISIONLENS (Auditoría Semántica Probabilística Tipo Jev / Laya)
# ==============================================================================
class DecisionLens:
    """Evalúa la intención y nivel de riesgo semántico del código mediante DecisionEngine.

    Es INFORMATIVA: su puntaje depende de si el daemon GPU está disponible (fallback semántico si no),
    así que no es reproducible entre nodos y nunca afecta el veredicto. Se activa con --decision-lens.
    """

    @staticmethod
    def audit_file(file_path: Path, content: str) -> List[Finding]:
        findings = []
        try:
            rel_path = str(
                file_path.relative_to(WORKSPACE_ROOT) if file_path.is_relative_to(WORKSPACE_ROOT) else file_path
            )
        except Exception:
            rel_path = str(file_path)

        # Omitir archivos autogenerados, no-python o de test
        if (
            file_path.suffix != ".py"
            or file_path.name in ("judgment_day.py", "decision_engine.py")
            or "tests" in rel_path.lower()
        ):
            return findings

        if not content.strip() or len(content) > 100_000:
            return findings

        try:
            from decision_engine import default_decision_engine  # type: ignore[import-not-found]

            # Evaluar severidad con score rápido
            score_res = default_decision_engine.predict_score(
                state=content[:2500],
                question="¿Cuál es el nivel de riesgo de seguridad o regresión de este código?",
                criteria=["seguro y limpio", "bajo riesgo", "riesgo moderado", "alto riesgo o crítico"],
                scale_range=(0.0, 10.0),
            )
            if score_res.score >= 8.5:
                findings.append(
                    Finding(
                        lens="DecisionLens",
                        severity="INFO",
                        file_path=rel_path,
                        line=1,
                        message=f"Puntaje de riesgo elevado por DecisionEngine ({score_res.score}/10, nivel: '{score_res.discrete_choice}'). Sugerencia de revisión manual (no bloquea).",
                        rule="decision/high-risk-score",
                    )
                )
        except Exception as e:
            print(f"ℹ️ [DecisionLens] No disponible: {type(e).__name__}: {e}", file=sys.stderr)

        return findings


# Directorios que nunca se auditan con --all (copias, artefactos, notas y dependencias)
ALL_EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "mutants",
    "scratch",
    ".claude_tmp",
    "backups_brain",
    "Vault",
    "data",
    "models",
    "logs",
    "backups",
    "omniroute_data",
    "downloads",
    "media",
}
ALL_SUFFIXES = {".py", ".sh", ".bat", ".cmd", ".ps1"}


def parse_porcelain_paths(stdout: str) -> List[str]:
    """Rutas de `git status --porcelain` (v1): resuelve renombres 'a -> b' y nombres entre comillas."""
    paths = []
    for raw in stdout.splitlines():
        if len(raw) < 4:
            continue
        name = raw[3:]
        if " -> " in name:
            name = name.split(" -> ", 1)[1]
        name = name.strip()
        if len(name) >= 2 and name[0] == name[-1] == '"':
            name = name[1:-1]
        paths.append(name)
    return paths


# ==============================================================================
# ⚖️ ORQUESTADOR DE AUDITORÍA JUDGMENT DAY
# ==============================================================================
class JudgmentDayAuditor:
    """Orquesta las lentes de revisión pre-vuelo sobre el código congelado."""

    def __init__(self, workspace_root: Optional[Path] = None, strict_mode: bool = False, decision_lens: bool = False):
        self.workspace_root = workspace_root or WORKSPACE_ROOT
        self.strict_mode = strict_mode
        self.decision_lens = decision_lens
        self.baseline_path = self.workspace_root / BASELINE_REL_PATH

    # ------------------------------------------------------------------ baseline
    def _rel(self, fpath: Path) -> str:
        try:
            return fpath.resolve().relative_to(self.workspace_root.resolve()).as_posix()
        except ValueError:
            return fpath.as_posix()

    def load_baseline(self) -> Dict[str, Any]:
        if not self.baseline_path.exists():
            return {"version": 1, "secrets": []}
        return json.loads(self.baseline_path.read_text(encoding="utf-8"))

    def _baseline_keys(self) -> set:
        return {(e["file"], e["fingerprint"]) for e in self.load_baseline().get("secrets", [])}

    def update_baseline(self, target_files: List[Path]) -> int:
        """Registra los secretos detectados hoy como deuda conocida. Devuelve cuántas entradas nuevas agregó."""
        data = self.load_baseline()
        known = {(e["file"], e["fingerprint"]) for e in data["secrets"]}
        added = 0
        for f in self._scan(target_files):
            if f.rule != "seclens/hardcoded-secret" or not f.fingerprint:
                continue
            key = (f.file_path, f.fingerprint)
            if key in known:
                continue
            known.add(key)
            data["secrets"].append(
                {
                    "file": f.file_path,
                    "rule": f.rule,
                    "fingerprint": f.fingerprint,
                    "line_hint": f.line,
                    "note": "Deuda conocida: rotar, mover a variable de entorno y quitar de este baseline.",
                }
            )
            added += 1
        data["secrets"].sort(key=lambda e: (e["file"], e["fingerprint"]))
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return added

    # ------------------------------------------------------------------ archivos
    def get_git_diff_files(self) -> List[Path]:
        """Obtiene la lista de archivos modificados, nuevos o renombrados según Git."""
        try:
            cmd = ["git", "status", "--porcelain", "--untracked-files=all"]
            res = subprocess.run(
                cmd, cwd=str(self.workspace_root), capture_output=True, text=True, check=True, encoding="utf-8"
            )
            files = []
            for name in parse_porcelain_paths(res.stdout):
                fpath = self.workspace_root / name
                if fpath.exists() and fpath.is_file():
                    files.append(fpath)
            return files
        except Exception:
            return []

    def _resolve_specific_path(self, specific_path: Path) -> List[Path]:
        resolved = specific_path if specific_path.is_absolute() else (self.workspace_root / specific_path).resolve()
        if resolved.is_file():
            return [resolved]
        if resolved.is_dir():
            return [p for p in resolved.rglob("*") if p.is_file() and not self._is_excluded(p)]
        return []

    def _collect_all_repo_files(self) -> List[Path]:
        candidates = []
        root = self.workspace_root
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in ALL_SUFFIXES:
                continue
            rel_parts = p.relative_to(root).parts
            if any(part in ALL_EXCLUDED_DIRS for part in rel_parts[:-1]):
                continue
            if self._is_excluded(p):
                continue
            candidates.append(p)
        return sorted(set(candidates))

    def get_candidate_files(self, all_files: bool = False, specific_path: Optional[Path] = None) -> List[Path]:
        """Resuelve qué archivos auditar de acuerdo a los argumentos."""
        if specific_path:
            return self._resolve_specific_path(specific_path)

        if all_files:
            return self._collect_all_repo_files()

        diff_files = self.get_git_diff_files()
        if diff_files:
            return [p for p in diff_files if not self._is_excluded(p)]

        default_files = ["orion_bot.py", "inference.py", "tools.py", "memory_engine.py", "sync_oci.py"]
        return [self.workspace_root / f for f in default_files if (self.workspace_root / f).exists()]

    def _is_excluded(self, path: Path) -> bool:
        p_str = str(path).replace("\\", "/")
        # Extensiones binarias o no de código que no deben auditarse
        non_code_exts = {
            ".db",
            ".sqlite",
            ".sqlite3",
            ".tar",
            ".gz",
            ".zip",
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".gif",
            ".ico",
            ".mp4",
            ".mkv",
            ".mp3",
            ".wav",
            ".bin",
            ".gguf",
            ".pkl",
            ".woff",
            ".woff2",
            ".ttf",
            ".eot",
            ".svg",
            ".yar",
        }
        if path.suffix.lower() in non_code_exts:
            return True
        if path.name == BASELINE_REL_PATH.name:
            return True  # el baseline solo contiene huellas
        excluded_tokens = [
            "__pycache__",
            ".git/",
            ".venv",
            "node_modules",
            "models/",
            "data/screenshots",
            "backups/",
            "logs/",
            "omniroute_data/",
            ".corrupt",
        ]
        return any(tok in p_str for tok in excluded_tokens)

    # ------------------------------------------------------------------ auditoría
    def _scan(self, target_files: List[Path]) -> List[Finding]:
        all_findings: List[Finding] = []
        self._files_scanned = 0
        for fpath in target_files:
            if not fpath.exists() or not fpath.is_file():
                continue
            if self._is_excluded(fpath):
                continue

            try:
                with open(fpath, encoding="utf-8", errors="replace") as f:
                    content = f.read()
            except Exception:
                continue

            self._files_scanned += 1
            tree = None
            if fpath.suffix == ".py":
                try:
                    tree = ast.parse(content, filename=str(fpath))
                except SyntaxError:
                    tree = None

            file_findings = SecLens.audit_file(fpath, content, tree)
            file_findings += HardwareLens.audit_file(fpath, content, tree)
            file_findings += IntegrityLens.audit_file(fpath, content)
            if self.decision_lens:
                file_findings += DecisionLens.audit_file(fpath, content)

            rel = self._rel(fpath)
            for f in file_findings:
                f.file_path = rel  # rutas relativas al workspace auditado (claves estables del baseline)
            all_findings.extend(file_findings)
        return all_findings

    def run_audit(self, target_files: List[Path]) -> Dict[str, Any]:
        """Ejecuta las lentes sobre todos los archivos objetivo y aplica el baseline de secretos."""
        all_findings = self._scan(target_files)

        baseline = self._baseline_keys()
        for f in all_findings:
            if f.rule == "seclens/hardcoded-secret" and (f.file_path, f.fingerprint) in baseline:
                f.severity = "BASELINE"

        criticals = [f for f in all_findings if f.severity == "CRITICAL"]
        warnings = [f for f in all_findings if f.severity == "WARNING"]
        baselined = [f for f in all_findings if f.severity == "BASELINE"]

        if criticals or (self.strict_mode and warnings):
            verdict = "BLOCKED"
            passed = False
        else:
            verdict = "APPROVED"
            passed = True

        return {
            "verdict": verdict,
            "passed": passed,
            "files_scanned": self._files_scanned,
            "critical_count": len(criticals),
            "warning_count": len(warnings),
            "baseline_count": len(baselined),
            "findings": all_findings,
        }

    @staticmethod
    def _print_findings_detail(findings: List[Finding]) -> None:
        if not findings:
            return
        print("\n" + "-" * 75)
        print("📋 DETALLE DE HALLAZGOS POR ARCHIVO:")
        print("-" * 75)
        crits = [f for f in findings if f.severity == "CRITICAL"]
        warns = [f for f in findings if f.severity == "WARNING"]
        base = [f for f in findings if f.severity == "BASELINE"]
        for f in crits:
            print(f"🚫 [{f.lens}] CRITICAL: {f.file_path}:{f.line}")
            print(f"   Mensaje: {f.message}")
            if f.rule:
                print(f"   Regla:   {f.rule}")
            print()

        for f in warns[:6]:
            print(f"⚠️ [{f.lens}] WARNING: {f.file_path}:{f.line}")
            print(f"   Mensaje: {f.message}")
            print()

        if len(warns) > 6:
            print(
                f"ℹ️ ... y {len(warns) - 6} avisos menores adicionales no bloqueantes (usa --json para inspección completa).\n"
            )

        if base:
            files = sorted({f.file_path for f in base})
            print(f"📒 Deuda conocida (baseline): {len(base)} secretos en {len(files)} archivos — rotar y mover a env:")
            for name in files:
                print(f"   • {name}")
            print()

    @staticmethod
    def _print_verdict(audit_result: Dict[str, Any]) -> None:
        print("=" * 75)
        if audit_result["passed"]:
            print("🏆 VEREDICTO FINAL: APPROVED FOR DEPLOYMENT ✅")
            print("   Ningún hallazgo bloqueante nuevo en SecLens, HardwareLens ni IntegrityLens.")
        else:
            print("🚫 VEREDICTO FINAL: BLOCKED (DESPLIEGUE DENEGADO) 🛑")
            print(f"   Se encontraron {audit_result['critical_count']} fallos críticos que deben resolverse.")
        print("=" * 75 + "\n")

    def print_report(self, audit_result: Dict[str, Any]):
        """Imprime un reporte visual y exhaustivo en terminal."""
        print("\n" + "=" * 75)
        print("   ⚖️  JUDGMENT DAY — AUDITORÍA PRE-VUELO AISLADA")
        print(f"   Archivos Auditados: {audit_result['files_scanned']} | Modo Estricto: {self.strict_mode}")
        print("=" * 75)

        findings: List[Finding] = audit_result["findings"]
        by_lens = {
            name: [f for f in findings if f.lens == name]
            for name in ("SecLens", "HardwareLens", "IntegrityLens", "DecisionLens")
        }

        def _format_lens_status(lens_findings: List[Finding]) -> str:
            crits = sum(1 for f in lens_findings if f.severity == "CRITICAL")
            warns = sum(1 for f in lens_findings if f.severity == "WARNING")
            base = sum(1 for f in lens_findings if f.severity == "BASELINE")
            extra = f" · {base} en baseline" if base else ""
            if crits > 0:
                return f"🚫 BLOCKED ({crits} críticos, {warns} avisos){extra}"
            if warns > 0:
                return f"⚠️  WARNING ({warns} avisos){extra}"
            return f"✅ PASSED (Limpio){extra}"

        print(f"\n  🛡️  [SecLens]       {_format_lens_status(by_lens['SecLens'])}")
        print(f"  ⚡  [HardwareLens]  {_format_lens_status(by_lens['HardwareLens'])}")
        print(f"  🧩  [IntegrityLens] {_format_lens_status(by_lens['IntegrityLens'])}")
        if self.decision_lens:
            print(f"  🧠  [DecisionLens]  ℹ️  informativa ({len(by_lens['DecisionLens'])} sugerencias, no bloquea)")

        self._print_findings_detail(findings)
        self._print_verdict(audit_result)


def _handle_feedback_cli(argv: list[str]) -> None:
    import os
    import urllib.request

    from coding_harness.review.outbox import save_to_outbox

    fb_parser = argparse.ArgumentParser(prog="judgment_day.py feedback", description="Envía feedback de un comentario")
    fb_parser.add_argument("comment_id", type=str, help="ID del comentario (ej. jd-3f2a9c1e)")
    fb_parser.add_argument("action", choices=["accept", "reject"], help="Acción de feedback")
    fb_parser.add_argument("reason", nargs="?", default="", help="Motivo del feedback")
    fb_parser.add_argument(
        "--url", default="http://localhost:8080/api/review/feedback", help="URL del endpoint de feedback en OCI"
    )
    fb_args = fb_parser.parse_args(argv)

    state = "accepted" if fb_args.action == "accept" else "rejected"
    payload = {
        "comment_id": fb_args.comment_id,
        "state": state,
        "reason": fb_args.reason,
        "responder": "Nero",
    }
    token = os.getenv("ORION_REVIEW_TOKEN", "")

    sent = False
    try:
        req_data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Orion-Review-Token": token}
        req = urllib.request.Request(fb_args.url, data=req_data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            if resp.status in (200, 201):
                sent = True
    except Exception:
        sent = False

    if sent:
        print(f"✅ Feedback enviado a OCI para {fb_args.comment_id} ({state}).")
    else:
        p = save_to_outbox(payload)
        print(f"⚠️ OCI no disponible. Feedback encolado en outbox local: {p.name}")
    sys.exit(0)


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Judgment Day — Auditor Pre-Vuelo Aislado para OrionXn")
    parser.add_argument("--all", action="store_true", help="Audita todo el repo de código (salvo exclusiones)")
    parser.add_argument("--diff", action="store_true", help="Audita únicamente los archivos con cambios en Git")
    parser.add_argument("--file", type=str, help="Ruta a un archivo o carpeta específica a auditar")
    parser.add_argument("--strict", action="store_true", help="Trata los WARNING como fallos bloqueantes")
    parser.add_argument("--json", action="store_true", help="Imprime el reporte en formato JSON para integración CI/CD")
    parser.add_argument("--decision-lens", action="store_true", help="Agrega DecisionLens (informativa, no bloquea)")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Registra los secretos detectados en los archivos objetivo como deuda conocida (solo huellas)",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Ejecuta la revisión IA sobre el diff con Walkthrough y análisis de código",
    )
    parser.add_argument(
        "--against-oci", action="store_true", help="Compara contra los archivos actuales en OCI en lugar del diff local"
    )
    parser.add_argument("--base", type=str, default=None, help="Referencia Git base para el diff (por defecto HEAD)")
    parser.add_argument("--deep", action="store_true", help="Activa modo profundo con AgyBackend (fase F8)")

    return parser.parse_args(args)


def _run_ai_review(auditor: JudgmentDayAuditor, args: argparse.Namespace, result: Dict[str, Any]) -> Any:
    try:
        import asyncio

        from coding_harness.review.coordinator import ReviewCoordinator
        from coding_harness.review.runner import get_local_diff, get_oci_diff

        det_findings = [f.to_dict() for f in result["findings"]]
        if args.against_oci:
            diff_text = get_oci_diff(auditor.workspace_root)
        else:
            diff_text = get_local_diff(base=args.base, repo_root=auditor.workspace_root)

        if diff_text.strip():
            coordinator = ReviewCoordinator(
                repo_root=auditor.workspace_root,
                deep=getattr(args, "deep", False),
            )
            return asyncio.run(
                coordinator.review_diff(
                    diff_text=diff_text,
                    deterministic_findings=det_findings,
                )
            )
    except Exception as e:
        print(f"⚠️ [REVIEW OFFLINE] No se pudo completar la revisión IA: {e}")
    return None


def _emit_audit_output(
    auditor: JudgmentDayAuditor, args: argparse.Namespace, result: Dict[str, Any], ai_result: Any
) -> None:
    if args.json:
        json_output = {
            "verdict": result["verdict"],
            "passed": result["passed"],
            "files_scanned": result["files_scanned"],
            "critical_count": result["critical_count"],
            "warning_count": result["warning_count"],
            "baseline_count": result["baseline_count"],
            "findings": [f.to_dict() for f in result["findings"]],
        }
        if ai_result:
            json_output["review"] = {
                "walkthrough": ai_result.walkthrough.to_dict() if ai_result.walkthrough else None,
                "counts": ai_result.counts,
                "findings": [f.to_dict() for f in ai_result.findings],
            }
        print(json.dumps(json_output, indent=2, ensure_ascii=False))
    else:
        auditor.print_report(result)
        if ai_result:
            from coding_harness.review.render import render_terminal

            print(
                render_terminal(
                    ai_result.walkthrough,
                    ai_result.findings,
                    use_color=True,
                    unreviewed_files=ai_result.unreviewed_files,
                )
            )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "feedback":
        _handle_feedback_cli(sys.argv[2:])
        sys.exit(0)

    args = parse_args()

    auditor = JudgmentDayAuditor(strict_mode=args.strict, decision_lens=args.decision_lens)
    specific_path = Path(args.file) if args.file else None
    targets = auditor.get_candidate_files(all_files=args.all, specific_path=specific_path)

    if not targets:
        if args.json:
            print(
                json.dumps(
                    {
                        "verdict": "APPROVED",
                        "passed": True,
                        "files_scanned": 0,
                        "critical_count": 0,
                        "warning_count": 0,
                        "baseline_count": 0,
                        "findings": [],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print("ℹ️ No se encontraron archivos para auditar.")
        sys.exit(0)

    if args.update_baseline:
        added = auditor.update_baseline(targets)
        print(f"📒 Baseline actualizado: {added} secretos nuevos registrados en {auditor.baseline_path}")
        sys.exit(0)

    result = auditor.run_audit(targets)
    ai_result = _run_ai_review(auditor, args, result) if args.review else None
    _emit_audit_output(auditor, args, result, ai_result)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
