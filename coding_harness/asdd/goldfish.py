"""ASDD Stage 3: Autonomous Goldfish Review Orchestrator."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from coding_harness.asdd._llm import call_structured_llm
from coding_harness.asdd.models import GoldfishFinding

logger = logging.getLogger("orionXn.coding_harness.asdd.goldfish")

DEFAULT_LENSES = [
    "zoom_out",
    "comprehension",
    "design_critic",
    "implementation_readiness",
]

SEVERITY_ORDER = {
    "BLOCKER": 5,
    "CRITICAL": 4,
    "MAJOR": 3,
    "MINOR": 2,
    "NIT": 1,
}


def load_rubric(lens_name: str, rubrics_dir: Path | str | None = None) -> str:
    """Load rubric markdown file for the specified Goldfish lens."""
    if rubrics_dir is not None:
        base_dir = Path(rubrics_dir)
    else:
        base_dir = Path(__file__).parent / "rubrics"

    rubric_file = base_dir / f"{lens_name}.md"
    if not rubric_file.exists():
        raise FileNotFoundError(f"Rubric file for lens '{lens_name}' not found at {rubric_file}")

    return rubric_file.read_text(encoding="utf-8")


async def run_goldfish_lens(
    lens_name: str,
    rubric_content: str,
    spec_markdown: str,
    codebase_context: str = "",
    *,
    max_retries: int = 3,
) -> list[GoldfishFinding]:
    """Run a single Goldfish lens against the spec with backoff on rate limits."""
    system_prompt = (
        f"You are the Goldfish Auditor executing the '{lens_name}' lens.\n"
        "Strictly adhere to the following evaluation rubric:\n\n"
        f"{rubric_content}\n\n"
        "Analyze the provided specification and return strictly a JSON object with key 'findings'."
    )

    user_prompt = (
        f"Specification Document:\n{spec_markdown}\n\n"
        f"Codebase Context:\n{codebase_context or 'None provided'}\n\n"
        "Produce your findings in strict JSON format."
    )

    delay = 1.0
    for attempt in range(max_retries):
        try:
            res = await call_structured_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout=120.0,
            )
            break
        except Exception as exc:
            err_msg = str(exc).lower()
            if "429" in err_msg or "rate" in err_msg or "quota" in err_msg:
                if attempt < max_retries - 1:
                    logger.warning(
                        "Rate limit on lens %s (attempt %d/%d). Backing off for %.1fs: %s",
                        lens_name,
                        attempt + 1,
                        max_retries,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                    delay *= 2.0
                    continue
            logger.error("Failed to run Goldfish lens '%s': %s", lens_name, exc)
            return []
    else:
        return []

    if not isinstance(res, dict):
        logger.warning("Lens '%s' did not return a dict: %s", lens_name, type(res))
        return []

    raw_findings = res.get("findings") or []
    findings: list[GoldfishFinding] = []

    for item in raw_findings:
        if isinstance(item, dict):
            severity = str(item.get("severity", "MINOR")).upper()
            if severity not in SEVERITY_ORDER:
                severity = "MINOR"
            action = str(item.get("action", "PROPOSE FIX")).upper()
            if action not in {"PROPOSE FIX", "CONTEST"}:
                action = "PROPOSE FIX"

            findings.append(
                GoldfishFinding(
                    lens=lens_name,
                    severity=severity,
                    file_path=str(item.get("file_path", "docs/specs/spec.md")),
                    line_range=str(item.get("line_range", "N/A")),
                    finding=str(item.get("finding", "")),
                    recommendation=str(item.get("recommendation", "")),
                    action=action,
                )
            )

    return findings


def reconcile_goldfish_findings(findings: list[GoldfishFinding]) -> list[GoldfishFinding]:
    """Deduplicate and reconcile overlapping findings across different review lenses."""
    deduped: dict[tuple[str, str, str], GoldfishFinding] = {}

    for f in findings:
        # Key on file, line range, and normalized finding gist (first 50 chars)
        gist = "".join(f.finding.lower().split())[:50]
        key = (f.file_path, f.line_range, gist)

        if key in deduped:
            existing = deduped[key]
            # Keep higher severity if duplicate
            if SEVERITY_ORDER.get(f.severity, 0) > SEVERITY_ORDER.get(existing.severity, 0):
                deduped[key] = f
        else:
            deduped[key] = f

    # Sort findings by severity descending
    sorted_findings = sorted(
        deduped.values(),
        key=lambda x: SEVERITY_ORDER.get(x.severity, 0),
        reverse=True,
    )
    return sorted_findings


async def run_goldfish_review(
    spec_markdown: str,
    rubric_dir: Path | str | None = None,
    codebase_context: str = "",
    *,
    lenses: list[str] | None = None,
    max_concurrency: int = 2,
) -> list[GoldfishFinding]:
    """Orchestrate all 4 Goldfish review lenses in parallel bounded by a concurrency semaphore."""
    active_lenses = lenses or DEFAULT_LENSES
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _run_bounded(lens_name: str) -> list[GoldfishFinding]:
        async with semaphore:
            try:
                rubric = load_rubric(lens_name, rubrics_dir=rubric_dir)
            except Exception as exc:
                logger.error("Failed to load rubric for %s: %s", lens_name, exc)
                return []
            return await run_goldfish_lens(
                lens_name=lens_name,
                rubric_content=rubric,
                spec_markdown=spec_markdown,
                codebase_context=codebase_context,
            )

    results = await asyncio.gather(*[_run_bounded(name) for name in active_lenses])
    all_findings: list[GoldfishFinding] = []
    for res_list in results:
        all_findings.extend(res_list)

    return reconcile_goldfish_findings(all_findings)
