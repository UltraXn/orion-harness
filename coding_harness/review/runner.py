"""Orquestador y ejecutor de revisión para Judgment Day AI (§10 y §11 de docs/judgment_day_ai_design.md).

Proporciona la interfaz unificada para:
- Extracción de diffs locales (HEAD o commits base).
- Extracción de diffs remotos contra OCI (diff OCI → local).
- Ejecución completa del pipeline (parseo, contexto, review pass, verificación escéptica, dedup y walkthrough).
- Resiliencia ante caídas de OmniRoute (no bloquea el despliegue).
"""

from __future__ import annotations

import asyncio
import difflib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .backends import AgyBackend, OmniRouteBackend, ReviewBackend
from .context import ContextBuilder, find_modified_symbols
from .diff import parse_diff
from .review import ReviewCache, ReviewPass, deduplicate_and_rank_findings
from .rules import JudgmentRules, load_judgment_rules
from .schema import ReviewFinding
from .walkthrough import Walkthrough, generate_walkthrough


@dataclass
class ReviewResult:
    walkthrough: Walkthrough | None
    findings: list[ReviewFinding] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    has_blocking: bool = False
    unreviewed_files: list[str] = field(default_factory=list)  # el backend falló: no es lo mismo que "limpio"

    def __post_init__(self):
        if not self.counts:
            crits = sum(1 for f in self.findings if f.severity.lower() == "critical")
            majors = sum(1 for f in self.findings if f.severity.lower() == "major")
            minors = sum(1 for f in self.findings if f.severity.lower() == "minor")
            nits = sum(1 for f in self.findings if f.severity.lower() == "nit")
            self.counts = {
                "critical": crits,
                "major": majors,
                "minor": minors,
                "nit": nits,
                "total": len(self.findings),
            }
        self.has_blocking = self.counts.get("critical", 0) > 0 or self.counts.get("major", 0) > 0


def get_local_diff(base: str | None = None, repo_root: Path | None = None) -> str:
    """Extrae el git diff del repositorio local, incluyendo archivos untracked."""
    root = repo_root or Path.cwd()
    cmd = ["git", "diff"]
    if base:
        cmd.extend([f"{base}...HEAD"])
    else:
        cmd.append("HEAD")

    diff_parts: list[str] = []
    try:
        res = subprocess.run(cmd, cwd=root, capture_output=True)
        if res.returncode == 0:
            out = res.stdout.decode("utf-8", errors="replace")
            if out.strip():
                diff_parts.append(out)
        elif not base:
            # Fallback a git diff sin HEAD si HEAD no dio resultados
            res_worktree = subprocess.run(["git", "diff"], cwd=root, capture_output=True)
            if res_worktree.returncode == 0:
                out_worktree = res_worktree.stdout.decode("utf-8", errors="replace")
                if out_worktree.strip():
                    diff_parts.append(out_worktree)

        # Archivos untracked (nuevos sin seguimiento). Con `base` se revisa un rango de commits: el árbol de
        # trabajo no entra. `-z` da las rutas crudas (sin comillas ni escapes octales en nombres no-ASCII).
        res_untracked = (
            subprocess.run(["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=root, capture_output=True)
            if not base
            else None
        )
        if res_untracked is not None and res_untracked.returncode == 0 and res_untracked.stdout:
            raw_untracked = res_untracked.stdout.decode("utf-8", errors="replace")
            untracked_paths = [p for p in raw_untracked.split("\0") if p]
            for u_path in untracked_paths:
                u_file = root / u_path
                if not u_file.is_file():
                    continue

                res_diff = subprocess.run(
                    ["git", "-c", "core.autocrlf=false", "diff", "--no-index", "--", "/dev/null", u_path],
                    cwd=root,
                    capture_output=True,
                )
                if res_diff.returncode in (0, 1) and res_diff.stdout:
                    u_diff = res_diff.stdout.decode("utf-8", errors="replace")
                    if u_diff:
                        diff_parts.append(u_diff)

        if not diff_parts:
            return ""

        combined = ""
        for part in diff_parts:
            if not part:
                continue
            if combined and not combined.endswith("\n"):
                combined += "\n"
            combined += part
        return combined
    except Exception:
        pass
    return ""


def build_oci_diff(
    repo_root: Path,
    files_to_compare: list[str],
    remote_file_fetcher: Callable[[str], str | None],
) -> str:
    """Construye un diff unificado entre la versión OCI (remota) y la versión local."""
    diff_chunks: list[str] = []

    for rel_path in files_to_compare:
        norm_path = rel_path.replace("\\", "/")
        local_file = repo_root / norm_path
        if not local_file.is_file():
            continue

        try:
            local_content = local_file.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        remote_content = remote_file_fetcher(norm_path)
        if remote_content is None:
            # Archivo nuevo (no existía en OCI)
            remote_lines: list[str] = []
        else:
            remote_lines = remote_content.replace("\r", "").split("\n")

        local_lines = local_content.replace("\r", "").split("\n")

        udiff = list(
            difflib.unified_diff(
                remote_lines,
                local_lines,
                fromfile=f"a/{norm_path}",
                tofile=f"b/{norm_path}",
                lineterm="",
            )
        )
        if udiff:
            diff_chunks.append("\n".join(udiff))

    return "\n".join(diff_chunks)


REVIEWABLE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".mjs", ".sh", ".toml", ".yml", ".yaml", ".ini", ".cfg"}

# Corre en OCI: recibe {ruta: md5 local sin CR} y devuelve el contenido de OCI solo de las rutas que difieren
# (None si el archivo no existe allí). Un archivo ilegible se omite: no es lo mismo que "nuevo".
_REMOTE_CHANGED = r"""
import hashlib, json, os, sys
base, want = sys.argv[1], json.loads(sys.stdin.read())
out = {}
for p, h in want.items():
    try:
        with open(os.path.join(base, p), "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        out[p] = None
        continue
    except OSError:
        continue
    if hashlib.md5(data.replace(b"\r", b"")).hexdigest() != h:
        out[p] = data.decode("utf-8", "replace")
print(json.dumps(out))
"""


def _is_reviewable(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return Path(name).suffix.lower() in REVIEWABLE_SUFFIXES or name.startswith("Dockerfile")


def get_oci_diff(repo_root: Path | None = None) -> str:
    """Diff OCI -> local de los archivos de código que difieren, con UNA conexión SSH (como oci_safe_push).

    Lanza RuntimeError si OCI no responde: el llamador avisa y sigue, en vez de revisar todo como "nuevo".
    """
    import hashlib
    import json
    import shlex

    import sync_oci  # type: ignore

    root = repo_root or Path.cwd()
    local_md5: dict[str, str] = {}
    for p in sync_oci.get_principal_files():
        rel = str(p).replace("\\", "/")
        local_file = root / rel
        if _is_reviewable(rel) and local_file.is_file():
            local_md5[rel] = hashlib.md5(local_file.read_bytes().replace(b"\r", b""), usedforsecurity=False).hexdigest()
    if not local_md5:
        return ""

    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        sync_oci.SSH_HOST,
        f"python3 -c {shlex.quote(_REMOTE_CHANGED)} {shlex.quote(sync_oci.REMOTE_BASE_DIR)}",
    ]
    res = subprocess.run(
        cmd, input=json.dumps(local_md5), capture_output=True, text=True, encoding="utf-8", timeout=300
    )
    if res.returncode != 0:
        raise RuntimeError(f"OCI no respondió al comparar archivos: {(res.stderr or res.stdout).strip()[:300]}")
    remote: dict[str, str | None] = json.loads(res.stdout)

    return build_oci_diff(root, list(remote), remote.get)


async def run_review(
    repo_root: Path,
    diff_text: str,
    backend: ReviewBackend | None = None,
    rules: JudgmentRules | None = None,
    cache: ReviewCache | None = None,
    deterministic_findings: list[dict[str, Any]] | None = None,
    verify_skeptical: bool = True,
    model_id: str = "omniroute",
    deep: bool = False,
    db_path: Path | None = None,
    verifier_backend: ReviewBackend | None = None,
) -> ReviewResult:
    """Ejecuta el ciclo de revisión IA completo con anclaje, dedup y walkthrough.

    `db_path` es la base con las lecciones de fallos (FTS5); por defecto, `hermes_memory.db` en la raíz del repo
    si existe (en un workspace temporal de GitHub no hay, y no se consultan).
    """
    if not diff_text.strip():
        return ReviewResult(walkthrough=None, findings=[], counts={}, has_blocking=False)

    if rules is None:
        rules = load_judgment_rules(repo_root)

    if backend is None:
        backend = AgyBackend() if deep else OmniRouteBackend()

    file_diffs = parse_diff(diff_text)
    if db_path is None and (Path(repo_root) / "hermes_memory.db").is_file():
        db_path = Path(repo_root) / "hermes_memory.db"
    builder = ContextBuilder(repo_root=repo_root, rules=rules, db_path=db_path)
    pass_runner = ReviewPass(
        backend=backend,
        cache=cache,
        model_id=model_id,
        verify_skeptical=verify_skeptical,
        verifier_backend=verifier_backend,
    )

    all_findings: list[ReviewFinding] = []
    unreviewed_files: list[str] = []

    for fd in file_diffs:
        rel_path = fd.path
        if rules.is_ignored(rel_path):
            continue

        local_path = repo_root / rel_path
        if local_path.is_file():
            try:
                post_content = local_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                post_content = ""
        else:
            post_content = ""

        # AST modified symbols
        modified_symbols = None
        if rel_path.endswith(".py") and post_content:
            modified_symbols = find_modified_symbols(post_content, fd.hunks)

        # Recorre el repo, lee archivos y consulta SQLite: fuera del event loop (en OCI es el loop del bot)
        ctx = await asyncio.to_thread(
            builder.build_file_context,
            file_diff=fd,
            post_content=post_content,
            deterministic_findings=deterministic_findings,
        )

        try:
            file_findings = await pass_runner.review_file(
                file_context=ctx,
                hunks=fd.hunks,
                content=post_content,
                modified_symbols=modified_symbols,
            )
            all_findings.extend(file_findings)
        except Exception:
            # Si el backend falla, registrar archivo no revisado y continuar sin crashear
            unreviewed_files.append(rel_path)

    # Deduplicación y ranking global
    clean_findings = deduplicate_and_rank_findings(
        all_findings,
        deterministic_findings=deterministic_findings,
        max_per_file=6,
        max_per_review=25,
    )

    # Generación de walkthrough
    try:
        wt = await generate_walkthrough(
            file_diffs=file_diffs,
            findings=clean_findings,
            backend=backend,
            unreviewed_files=unreviewed_files,
        )
    except Exception:
        wt = None

    return ReviewResult(
        walkthrough=wt,
        findings=clean_findings,
        unreviewed_files=unreviewed_files,
    )
