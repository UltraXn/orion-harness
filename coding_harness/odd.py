#!/usr/bin/env python3
"""
Motor ODD (Organic-Driven Development) para OrionXn
Gestiona el ciclo de vida de los ledgers de tareas, la sincronización de estado
con la memoria persistente (Hermes / SQLite) y la validación de recibos (RDD).
"""

import datetime
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

# Asegurar codificación UTF-8 en terminal de Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _slugify(text: str) -> str:
    """Convierte un texto arbitrario en un slug válido para nombres de archivo."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")
    cleaned = re.sub(r"[^\w\s-]", "", normalized).strip().lower()
    return re.sub(r"[-\s]+", "-", cleaned)


def _check_py_compile(py_file: Path) -> bool:
    try:
        import py_compile

        py_compile.compile(str(py_file), doraise=True)
        return True
    except Exception:
        return False


class ODDEngine:
    """
    Orquestador ODD para tareas en Orion.
    Mantiene ledgers vivos, versionamiento en SQLite y verificación RDD.
    """

    def __init__(self, workspace_root: Optional[Path] = None, memory_engine: Optional[Any] = None):
        self.workspace_root = Path(workspace_root or Path(__file__).resolve().parent.parent)
        self.odd_dir = self.workspace_root / ".superpowers" / "odd"
        self.template_path = self.odd_dir / "TEMPLATE.md"
        self._memory_engine = memory_engine

    @property
    def memory_engine(self) -> Any:
        if self._memory_engine is None:
            try:
                sys.path.insert(0, str(self.workspace_root))
                from memory_engine import GraphAwareMemoryEngine

                self._memory_engine = GraphAwareMemoryEngine()
            except Exception as e:
                print(f"⚠️ [ODD] No se pudo inicializar GraphAwareMemoryEngine: {e}")
                self._memory_engine = None
        return self._memory_engine

    def create_ledger(
        self,
        feature_name: str,
        tier: int = 2,
        branch: str = "",
    ) -> Path:
        """Crea un nuevo ledger ODD a partir de la plantilla oficial."""
        self.odd_dir.mkdir(parents=True, exist_ok=True)
        slug = _slugify(feature_name)
        today_str = datetime.date.today().isoformat()
        filename = f"{today_str}-{slug}.md"
        target_path = self.odd_dir / filename

        tier_label = {
            1: "Tier 1 (Micro / Quick)",
            2: "Tier 2 (Media)",
            3: "Tier 3 (Arquitectural / Core)",
        }.get(tier, f"Tier {tier}")

        if self.template_path.exists():
            content = self.template_path.read_text(encoding="utf-8")
        else:
            content = (
                "# ODD Ledger — [Nombre de la Feature / Refactor]\n"
                "- **Fecha:** YYYY-MM-DD\n"
                "- **Complejidad:** Tier 2 (Media)\n"
                "- **Rama / Worktree:** `feat/...`\n\n"
                "## 3. 🧩 Slices Atómicos (< 400 líneas)\n"
                "- [ ] Slice 1: Implementación inicial\n\n"
                "## 4. 🧾 Recibos de Evidencia (Receipt-Driven Development / RDD)\n"
                "| Tipo de Recibo | Comando | Resultado | Estado |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| **Suite de Tests** | `pytest` | Pendiente | ⏳ Pendiente |\n"
                "| **Integridad AST** | `py_compile` | Pendiente | ⏳ Pendiente |\n"
                "| **Judgment Day 3-Lens** | `python sync_oci.py audit` | Pendiente | ⏳ Pendiente |\n"
            )

        # Reemplazar placeholders en la plantilla
        content = re.sub(r"\[Nombre(?: de la Feature / Refactor)?\]", feature_name, content)
        content = content.replace("YYYY-MM-DD", today_str)
        content = re.sub(r"- \*\*Complejidad:\*\*.*$", f"- **Complejidad:** {tier_label}", content, flags=re.MULTILINE)
        if branch:
            if "Rama / Worktree:" in content:
                content = content.replace("`feat/...` o `fix/...`", f"`{branch}`")
                content = content.replace("`feat/...`", f"`{branch}`")
            else:
                content = content.replace(
                    f"- **Complejidad:** {tier_label}\n",
                    f"- **Complejidad:** {tier_label}\n- **Rama / Worktree:** `{branch}`\n",
                )

        target_path.write_text(content, encoding="utf-8")
        return target_path

    def parse_ledger(self, ledger_path: Path) -> Dict[str, Any]:
        """Analiza un ledger ODD extrayendo tareas, progreso y metadatos."""
        content = ledger_path.read_text(encoding="utf-8")
        title_match = re.search(r"# ODD Ledger — (.*?)(?:\n|$)", content)
        feature_name = title_match.group(1).strip() if title_match else ledger_path.stem

        total_tasks = 0
        completed_tasks = 0
        tasks: List[Dict[str, Any]] = []

        for line in content.splitlines():
            line_strip = line.strip()
            if line_strip.startswith("- [ ]") or line_strip.startswith("- [x]"):
                is_completed = line_strip.startswith("- [x]")
                task_desc = line_strip[5:].strip()
                tasks.append({"description": task_desc, "completed": is_completed})
                total_tasks += 1
                if is_completed:
                    completed_tasks += 1

        progress_pct = (completed_tasks / total_tasks * 100.0) if total_tasks > 0 else 0.0

        return {
            "feature_name": feature_name,
            "path": str(ledger_path),
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "progress_pct": round(progress_pct, 1),
            "tasks": tasks,
        }

    def sync_to_memory(self, ledger_path: Path) -> Dict[str, Any]:
        """Sincroniza el ledger como observación persistente en Hermes Memory."""
        parsed = self.parse_ledger(ledger_path)
        content = ledger_path.read_text(encoding="utf-8")
        slug = _slugify(parsed["feature_name"])
        topic_key = f"odd/tasks/{slug}"

        if not self.memory_engine or not hasattr(self.memory_engine, "save_observation"):
            return {
                "status": "warning",
                "message": "Memory engine no disponible para persistencia.",
                "topic_key": topic_key,
                "revision_count": 0,
            }

        res = self.memory_engine.save_observation(
            title=f"ODD Task: {parsed['feature_name']}",
            content=content,
            type="task",
            topic_key=topic_key,
            scope="project",
            project="orionXn",
        )
        res["topic_key"] = topic_key
        return res

    def stamp_receipts(self, ledger_path: Path, receipts: Dict[str, Dict[str, str]]) -> str:
        """Actualiza la tabla de recibos en el markdown del ledger con evidencia verificada."""
        content = ledger_path.read_text(encoding="utf-8")
        lines = content.splitlines()
        updated_lines: List[str] = []

        for line in lines:
            for receipt_name, data in receipts.items():
                if f"**{receipt_name}**" in line or receipt_name in line:
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 5:
                        # parts: ['', Tipo, Comando, Resultado, Estado, '']
                        parts[3] = data.get("resultado", parts[3])
                        parts[4] = data.get("estado", parts[4])
                        line = f"| {' | '.join(parts[1:-1])} |"
                        break
            updated_lines.append(line)

        new_content = "\n".join(updated_lines)
        ledger_path.write_text(new_content, encoding="utf-8")
        return new_content

    def run_rdd_verification(
        self,
        ledger_path: Optional[Path] = None,
        test_path: Optional[str] = None,
        strict_audit: bool = False,
    ) -> Dict[str, Any]:
        """
        Ejecuta la cadena de verificación RDD (Receipt-Driven Development):
        1. Pytest suite
        2. Compilación AST con py_compile
        3. Judgment Day (3 lentes)
        4. Estampado de recibos si se provee ledger_path
        """
        receipts: Dict[str, Dict[str, str]] = {}
        all_passed = True

        # 1. Pytest
        test_target = test_path or "tests/"
        print(f"\n🧪 [RDD • 1/3] Ejecutando suite de pruebas: {test_target}...")
        py_cmd = [sys.executable, "-m", "pytest", test_target, "-q"]
        pytest_res = subprocess.run(
            py_cmd,
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if pytest_res.returncode == 0:
            summary = pytest_res.stdout.strip().splitlines()[-1] if pytest_res.stdout else "Tests passed"
            receipts["Suite de Tests"] = {"resultado": summary, "estado": "✅ APROBADO"}
        else:
            summary = pytest_res.stdout.strip().splitlines()[-1] if pytest_res.stdout else "Tests failed"
            receipts["Suite de Tests"] = {"resultado": summary, "estado": "❌ FALLO"}
            all_passed = False

        # 2. Compilación AST
        print("\n🧩 [RDD • 2/3] Verificando compilación AST (py_compile)...")
        ast_errors = sum(
            1 for py_file in (self.workspace_root / "scripts").glob("*.py") if not _check_py_compile(py_file)
        )

        if ast_errors == 0:
            receipts["Integridad AST"] = {"resultado": "0 errores de sintaxis", "estado": "✅ APROBADO"}
        else:
            receipts["Integridad AST"] = {"resultado": f"{ast_errors} errores de sintaxis", "estado": "❌ FALLO"}
            all_passed = False

        # 3. Judgment Day
        print("\n⚖️ [RDD • 3/3] Ejecutando Judgment Day 3-Lens Auditor...")
        try:
            from coding_harness.judgment_day import JudgmentDayAuditor

            auditor = JudgmentDayAuditor(workspace_root=self.workspace_root, strict_mode=strict_audit)
            targets = []
            if ledger_path and ledger_path.exists():
                ledger_text = ledger_path.read_text(encoding="utf-8")
                # Extraer rutas de archivos listadas como - `archivo.py`
                for line in ledger_text.splitlines():
                    match = re.search(r"-\s+`([^`]+)`", line)
                    if match:
                        fpath = self.workspace_root / match.group(1).strip()
                        if fpath.exists() and fpath.is_file():
                            targets.append(fpath)

            if not targets:
                targets = auditor.get_candidate_files(all_files=False)

            jd_res = auditor.run_audit(targets)
            if jd_res["passed"]:
                receipts["Judgment Day 3-Lens"] = {
                    "resultado": f"PASS ({len(targets)} archivos: SecLens, HardwareLens, IntegrityLens)",
                    "estado": "✅ APROBADO",
                }
            else:
                receipts["Judgment Day 3-Lens"] = {
                    "resultado": f"FAIL ({len(jd_res.get('issues', []))} issues detectados)",
                    "estado": "❌ FALLO",
                }
                all_passed = False
        except Exception as e:
            receipts["Judgment Day 3-Lens"] = {"resultado": f"Error audit: {e}", "estado": "⚠️ ERROR"}
            all_passed = False

        # Estampar en ledger si existe
        if ledger_path and ledger_path.exists():
            self.stamp_receipts(ledger_path, receipts)
            self.sync_to_memory(ledger_path)

        return {"passed": all_passed, "receipts": receipts}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Motor ODD (Organic-Driven Development) para OrionXn")
    subparsers = parser.add_subparsers(dest="subcommand", help="Comandos de ODD")

    # create
    create_parser = subparsers.add_parser("create", help="Crea un nuevo ledger ODD a partir de la plantilla")
    create_parser.add_argument("feature_name", help="Nombre descriptivo de la feature o refactor")
    create_parser.add_argument("--tier", type=int, choices=[1, 2, 3], default=2, help="Nivel de complejidad ODD")
    create_parser.add_argument("--branch", default="", help="Rama o worktree asociado")

    # parse / status
    status_parser = subparsers.add_parser("status", help="Muestra el progreso de un ledger ODD")
    status_parser.add_argument("ledger_file", nargs="?", help="Ruta o nombre del ledger")

    # sync
    sync_parser = subparsers.add_parser("sync", help="Sincroniza un ledger con Hermes Memory")
    sync_parser.add_argument("ledger_file", help="Ruta del ledger a sincronizar")

    # rdd
    rdd_parser = subparsers.add_parser("rdd", help="Ejecuta la suite de verificación y estampa recibos RDD")
    rdd_parser.add_argument("--ledger", help="Ruta específica del ledger a estampar")
    rdd_parser.add_argument("--feature", help="Nombre o slug de la feature")
    rdd_parser.add_argument("--test-path", default="tests/test_odd_engine.py", help="Ruta de tests a ejecutar")
    rdd_parser.add_argument("--strict", action="store_true", help="Modo estricto para Judgment Day")

    args = parser.parse_args()
    engine = ODDEngine()

    if args.subcommand == "create":
        path = engine.create_ledger(args.feature_name, tier=args.tier, branch=args.branch)
        print(f"✅ [ODD] Ledger creado exitosamente en: {path}")
    elif args.subcommand == "status":
        odd_dir = engine.workspace_root / ".superpowers" / "odd"
        if args.ledger_file:
            target = Path(args.ledger_file)
            if not target.is_absolute():
                target = odd_dir / args.ledger_file
            if not target.exists():
                print(f"❌ [ODD] No se encontró el ledger en: {target}")
                sys.exit(1)
            parsed = engine.parse_ledger(target)
            print(f"\n📋 [ODD LEDGER] {parsed['feature_name']}")
            print(f"📊 Progreso: {parsed['completed_tasks']}/{parsed['total_tasks']} ({parsed['progress_pct']}%)")
            for t in parsed["tasks"]:
                mark = "✅" if t["completed"] else "⏳"
                print(f"  {mark} {t['description']}")
        else:
            ledgers = list(odd_dir.glob("*.md"))
            print(f"\n📂 [ODD LEDGERS ACTIVOS] ({len(ledgers)} encontrados):")
            for lg in ledgers:
                if lg.name == "TEMPLATE.md":
                    continue
                parsed = engine.parse_ledger(lg)
                print(f"  • {lg.name}: {parsed['completed_tasks']}/{parsed['total_tasks']} ({parsed['progress_pct']}%)")
    elif args.subcommand == "sync":
        target = Path(args.ledger_file)
        if not target.is_absolute():
            target = engine.workspace_root / ".superpowers" / "odd" / args.ledger_file
        res = engine.sync_to_memory(target)
        print(
            f"🧠 [ODD] Sincronización en memoria: {res.get('status')} (Topic: {res.get('topic_key')}, Rev: {res.get('revision_count')})"
        )
    elif args.subcommand == "rdd":
        ledger_path = None
        if args.ledger:
            ledger_path = Path(args.ledger)
        elif args.feature:
            slug = _slugify(args.feature)
            candidates = list((engine.workspace_root / ".superpowers" / "odd").glob(f"*{slug}*.md"))
            if candidates:
                ledger_path = candidates[0]

        res = engine.run_rdd_verification(
            ledger_path=ledger_path,
            test_path=args.test_path,
            strict_audit=args.strict,
        )
        print("\n🧾 [RDD RESULTADO]")
        for k, v in res["receipts"].items():
            print(f"  • {k}: {v['estado']} ({v['resultado']})")
        sys.exit(0 if res["passed"] else 1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
