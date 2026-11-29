<div align="center">
  <img src="docs/brand/orionxn-app-icon.svg" alt="OrionXn Coding Harness" width="112" height="112" />
  <h1>orion-harness</h1>
  <p><strong>Autonomous Coding &amp; ASDD Execution Harness</strong> · Isolated Git Worktrees · Locked TDD · Diff-Scoped AST Mutation Gate · Fail-Closed Safety</p>
</div>

---

`orion-harness` es el motor autónomo de ingeniería de software extraído del ecosistema **OrionXn**. Convierte una idea o tarea técnica en código verificado sobre worktrees Git aislados, imponiendo contratos fail-closed antes de permitir cualquier commit.

## Arquitectura y etapas

1. **Aislamiento en worktree (`worktree_ops.py`)**: Cada tarea o slice opera en una rama y worktree dedicados; ante fallos de compuerta revierte limpiamente sin contaminar `main`.
2. **Pipeline ASDD de 6 etapas (`coding_harness/asdd/`)**:
   - *Elicit &amp; Arbitrate* (`elicit.py`, `adr.py`): resuelve ambigüedades arquitectónicas y emite ADRs.
   - *Codebase Probe* (`probe.py`): indexa símbolos AST reales para anclar especificaciones sin inventar APIs.
   - *Spec &amp; ODD Ledger* (`spec.py`, `odd.py`): genera especificaciones verificables y ledgers ODD con trazabilidad.
   - *Multi-Lens Review* (`goldfish.py`): revisión paralela con rúbricas de comprensión, diseño, readiness y zoom-out.
   - *Locked Test Authoring* (`test_author.py`): genera tests iniciales en estado **RED** y bloquea hashes SHA-256 (`locked_tests`) para impedir que el implementador modifique o relaje las aserciones.
   - *Implement, Verify &amp; Report* (`loop.py`, `verifier.py`, `report.py`): bucle nativo o por backends CLI (`acp_cli`, `claude_code`).
3. **Compuertas de verificación (`verifier.py`, `coding_harness/testing/`, `coding_harness/judgment_day.py`)**:
   - Compilación AST (`py_compile`), `ruff`, `pytest`, detector de marcadores de supresión (`# nosec` / `# safe-sql`).
   - **AST Diff Mutation Gate** (`coding_harness/testing/diff_mutation.py`): muta únicamente las líneas modificadas por el diff (`zero-copy` vía `meta_path`) y exige cobertura efectiva de tests.
   - **Adversarial Judge** (`coding_harness/testing/adversarial_judge.py`): lentes críticos independientes con reproducción demostrable.
   - **SecLens SAST (`judgment_day.py`)**: análisis estático anti-SQLi, `eval`/`exec`, comandos destructivos y fuga de secretos.
4. **Seguridad y redacción (`safety.py`, `fs_tools.py`, `approvals.py`)**:
   - Sandbox estricto de workspace (bloqueo de symlinks salientes y rutas protegidas).
   - Redacción automática de credenciales (`scrub_env`, `redact_secrets`), ediciones deterministas con *hashline* (`hashline.py`) y registro SQLite WAL para aprobaciones remotas (`approvals.py`).

## Instalación rápida

```bash
python -m venv .venv
.venv/Scripts/activate   # Windows (o source .venv/bin/activate en Linux/macOS)
pip install -e ".[dev]"
```

Configura un endpoint compatible con OpenAI (OmniRoute, OpenRouter, vLLM, Ollama u OpenAI):

```bash
cp .env.example .env
```

## Uso rápido

```bash
# Ejecutar tests standalone del harness
pytest -q

# Ejecutar CLI sobre un repositorio objetivo
orion-harness --repo /ruta/al/repo --goal "Agrega validación estricta en X"
```

## Ecosistema OrionXn

- Bot &amp; Gateway Core: [`UltraXn/OrionXn`](https://github.com/UltraXn/OrionXn)
- Autonomous Coding Harness: **`UltraXn/orion-harness`**
- Native Rust Desktop HUD: [`UltraXn/orion-gpui`](https://github.com/UltraXn/orion-gpui)
