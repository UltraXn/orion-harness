"""Reglas de revisión por ruta y perfiles de stack (§4.4 de docs/judgment_day_ai_design.md).

Carga `.judgment.yaml` con `language`, `path_instructions` e `ignore`. Expande llaves `{a,b}` y globs `**`.
Si falta el archivo de configuración, aplica un perfil por defecto según el stack detectado en el repo.
Extrae secciones relevantes de `AGENTS.md` y `CLAUDE.md`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger("orionXn.reviewer")


def expand_braces(pattern: str) -> list[str]:
    """Expande llaves `{a,b,c}` en una lista de patrones planos (producto cartesiano si hay varias)."""
    start = pattern.find("{")
    if start == -1:
        return [pattern]
    end = pattern.find("}", start)
    if end == -1:
        return [pattern]

    prefix = pattern[:start]
    inside = pattern[start + 1 : end]
    suffix = pattern[end + 1 :]

    options = inside.split(",")
    if len(options) == 1 and options[0] == "":
        return [pattern]

    expanded: list[str] = []
    for opt in options:
        sub_pattern = f"{prefix}{opt}{suffix}"
        expanded.extend(expand_braces(sub_pattern))

    return expanded


def _compile_single_glob(pat: str) -> re.Pattern[str]:
    """Convierte un patrón glob plano (sin llaves) con soporte de `**`, `*` y `?` a regex."""
    pat = pat.replace("\\", "/").strip()
    if pat.startswith("./"):
        pat = pat[2:]

    parts: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                i += 2
                if i < n and pat[i] == "/":
                    i += 1
                    parts.append("(?:.+/)?")
                else:
                    parts.append(".*")
            else:
                parts.append("[^/]*")
                i += 1
        elif c == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(c))
            i += 1

    return re.compile(f"^{''.join(parts)}$")


def glob_match(pattern: str, file_path: str) -> bool:
    """Comprueba si `file_path` coincide con `pattern`, soportando `**` y llaves `{a,b}`."""
    norm_path = file_path.replace("\\", "/").strip()
    if norm_path.startswith("./"):
        norm_path = norm_path[2:]

    for sub_pat in expand_braces(pattern):
        sub_norm = sub_pat.replace("\\", "/").strip()
        if sub_norm.startswith("./"):
            sub_norm = sub_norm[2:]

        # Coincidencia literal directa
        if sub_norm == norm_path:
            return True

        regex = _compile_single_glob(sub_norm)
        if regex.match(norm_path):
            return True

    return False


def detect_stack(repo_root: Path | str) -> str:
    """Detecta el stack tecnológico predominante según los manifiestos en la raíz."""
    root = Path(repo_root)
    if (root / "pyproject.toml").exists() or (root / "requirements.txt").exists() or (root / "setup.py").exists():
        return "python"
    if (root / "package.json").exists() or (root / "tsconfig.json").exists():
        return "typescript"
    return "generic"


@dataclass
class JudgmentRules:
    language: str = "es"
    path_instructions: list[dict[str, str]] = field(default_factory=list)
    ignore: list[str] = field(default_factory=list)

    def is_ignored(self, file_path: str) -> bool:
        """Determina si una ruta está en la lista de exclusiones de revisión."""
        return any(glob_match(pattern, file_path) for pattern in self.ignore)

    def get_instructions_for_path(self, file_path: str) -> list[str]:
        """Obtiene todas las instrucciones específicas que aplican a la ruta."""
        matching: list[str] = []
        for entry in self.path_instructions:
            pattern = entry.get("path", "")
            instructions = entry.get("instructions", "").strip()
            if pattern and instructions and glob_match(pattern, file_path):
                matching.append(instructions)
        return matching

    def get_guidelines_for_path(self, file_path: str, repo_root: Path | str | None = None) -> list[str]:
        """Extrae secciones relevantes de AGENTS.md y CLAUDE.md según la ruta."""
        if repo_root is None:
            return []
        return extract_relevant_guidelines(file_path, Path(repo_root))


def extract_relevant_guidelines(file_path: str, repo_root: Path) -> list[str]:
    """Extrae secciones de AGENTS.md y CLAUDE.md pertinentes a `file_path`."""
    norm_path = file_path.replace("\\", "/").strip()
    path_obj = Path(norm_path)
    base_name = path_obj.name
    parent_parts = [p for p in path_obj.parts[:-1] if p not in (".", "..")]

    relevant: list[str] = []

    for doc_name in ("AGENTS.md", "CLAUDE.md"):
        doc_path = repo_root / doc_name
        if not doc_path.exists():
            continue

        try:
            content = doc_path.read_text(encoding="utf-8")
        except Exception:
            continue

        # Separar por encabezados Markdown (## o #)
        sections = re.split(r"\n(?=##?\s+)", content)
        for sec in sections:
            sec_clean = sec.strip()
            if not sec_clean:
                continue

            lines = sec_clean.split("\n")
            header = lines[0].lower()
            body = "\n".join(lines[1:]).lower()

            is_match = False

            # 1. Coincidencia por nombre exacto del archivo
            if (
                base_name.lower() in header
                or base_name.lower() in body
                or norm_path.lower() in body
                or norm_path.lower() in header
            ):
                is_match = True
            # 3. Coincidencia por carpeta padre distintiva (ej. 'navigator', 'orion-bridge', 'careers')
            else:
                for part in parent_parts:
                    if len(part) >= 4 and (part.lower() in header or f"{part.lower()}/" in body):
                        is_match = True
                        break

            if is_match:
                relevant.append(sec_clean)

    return relevant


def load_judgment_rules(repo_root: Path | str | None = None) -> JudgmentRules:
    """Carga .judgment.yaml si existe, o aplica el perfil por defecto según stack detectado."""
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    yaml_path = root / ".judgment.yaml"

    if yaml_path.exists():
        try:
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(
                    f"El contenido de {yaml_path.name} debe ser un diccionario/mapping, pero se obtuvo {type(data).__name__}"
                )
            language = str(data.get("language", "es"))
            path_instructions = list(data.get("path_instructions") or [])
            ignore = list(data.get("ignore") or [])
            return JudgmentRules(
                language=language,
                path_instructions=path_instructions,
                ignore=ignore,
            )
        except Exception as err:
            logger.warning("No se pudo parsear %s: %s. Usando perfil por defecto.", yaml_path, err)

    # Perfil por defecto
    stack = detect_stack(root)
    if stack == "python":
        return JudgmentRules(
            language="es",
            path_instructions=[
                {
                    "path": "**/*.py",
                    "instructions": (
                        "Código Python 3.11+: tipado estricto, manejo seguro de recursos y excepciones, "
                        "consultas SQLite con timeout >= 30.0 y parámetros '?'. Nada bloqueante dentro de async def."
                    ),
                }
            ],
            ignore=[
                "mutants/**",
                "scratch/**",
                "Vault/**",
                ".git/**",
                "__pycache__/**",
                ".venv/**",
                "*.pyc",
            ],
        )
    elif stack == "typescript":
        return JudgmentRules(
            language="es",
            path_instructions=[
                {
                    "path": "**/*.{ts,tsx}",
                    "instructions": (
                        "TypeScript estricto: sin any, dependencias de hooks exhaustivas en useEffect, "
                        "componentes limpios y manejo de errores explícito."
                    ),
                }
            ],
            ignore=[
                "node_modules/**",
                "dist/**",
                ".next/**",
                ".git/**",
            ],
        )

    return JudgmentRules(
        language="es",
        path_instructions=[],
        ignore=[".git/**"],
    )
