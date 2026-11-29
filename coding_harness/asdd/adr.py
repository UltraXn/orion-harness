"""Architecture Decision Record (ADR) generator and persistence helper."""

from __future__ import annotations

import os
import re
from pathlib import Path

from coding_harness.asdd.models import Decision


def _slugify(text: str) -> str:
    """Convert text into a clean filesystem and URL-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    text = text.strip("-")
    return text[:60] or "decision"


def format_adr_document(decision: Decision, index: int = 1) -> str:
    """Format an architectural decision as a markdown ADR document (MADR style)."""
    status_label = "Needs Review" if decision.needs_review else "Accepted"
    options_md = "\n".join(f"- {opt}" for opt in decision.options)

    lines = [
        f"# ADR-{index:04d}: {decision.question}",
        "",
        f"- **Status:** {status_label}",
        f"- **Decision ID:** `{decision.decision_id}`",
        f"- **Run ID:** `{decision.run_id}`",
        f"- **Arbiter Status:** `{decision.arbiter_status}`",
        f"- **Created At:** {decision.created_at}",
        "",
        "## Context and Problem Statement",
        "",
        decision.question,
        "",
        "## Considered Options",
        "",
        options_md or "- None specified",
        "",
        "## Decision Outcome",
        "",
        f"Chosen option: **{decision.selected_option}**",
        "",
        f"Status: **{status_label}**",
        "",
        "### Rationale",
        "",
        decision.rationale or "No rationale provided.",
        "",
        "## Pros and Cons of the Options",
        "",
    ]

    for opt in decision.options:
        is_chosen = opt == decision.selected_option
        badge = " *(Selected)*" if is_chosen else ""
        lines.extend(
            [
                f"### Option: {opt}{badge}",
                "",
                "- Good, because it addresses the target architectural constraint."
                if is_chosen
                else "- Considered but not selected for this slice.",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def _get_next_adr_index(adr_dir: Path) -> int:
    """Inspect adr_dir to find the next sequential ADR integer index."""
    if not adr_dir.exists():
        return 1

    max_idx = 0
    pattern = re.compile(r"^(\d{4})-.*\.md$")
    for file in adr_dir.iterdir():
        if file.is_file():
            match = pattern.match(file.name)
            if match:
                idx = int(match.group(1))
                if idx > max_idx:
                    max_idx = idx

    return max_idx + 1


def save_adr_document(
    decision: Decision,
    adr_dir: Path | str,
    index: int | None = None,
) -> Path:
    """Persist an ADR markdown document to adr_dir with sequential naming."""
    adr_dir_path = Path(adr_dir)
    os.makedirs(adr_dir_path, exist_ok=True)

    if index is None:
        index = _get_next_adr_index(adr_dir_path)

    slug = _slugify(decision.question)
    filename = f"{index:04d}-{slug}.md"
    file_path = adr_dir_path / filename

    content = format_adr_document(decision, index=index)
    file_path.write_text(content, encoding="utf-8", newline="\n")

    decision.adr_path = str(file_path)
    return file_path


def save_all_adrs(
    decisions: list[Decision],
    adr_dir: Path | str,
) -> list[Path]:
    """Persist a list of decisions as sequential ADR files in adr_dir."""
    adr_dir_path = Path(adr_dir)
    os.makedirs(adr_dir_path, exist_ok=True)

    current_idx = _get_next_adr_index(adr_dir_path)
    paths: list[Path] = []

    for d in decisions:
        path = save_adr_document(d, adr_dir_path, index=current_idx)
        paths.append(path)
        current_idx += 1

    return paths
