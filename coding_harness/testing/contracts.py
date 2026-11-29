from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from coding_harness.contracts import MutantResult as HarnessMutantResult
    from coding_harness.contracts import MutationReport as HarnessMutationReport

MutantStatus = Literal["killed", "survived", "timeout", "equivalent_skipped"]
AdversarialLens = Literal["logic_edge", "security_invariant"]
FindingSeverity = Literal["critical", "major", "minor", "nit"]
JudgeStatus = Literal["proven", "confirmed_static", "refuted", "unproven", "unverified"]
VerificationMode = Literal["fast", "full"]

_VALID_LENSES = frozenset({"logic_edge", "security_invariant"})
_VALID_SEVERITIES = frozenset({"critical", "major", "minor", "nit"})


@dataclass
class MutantSpec:
    """Single AST mutation candidate targeting a specific source line."""

    mutant_id: str
    module_name: str
    file_path: str
    line_no: int
    operator: str
    description: str
    mutated_code: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this mutant specification to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class MutantResult:
    """Execution outcome for a single AST mutant."""

    mutant_id: str
    file_path: str
    line_no: int
    operator: str
    description: str
    status: MutantStatus
    duration_ms: float
    error_excerpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this mutant result to a JSON-compatible dictionary."""
        return asdict(self)

    def to_harness_result(self) -> HarnessMutantResult:
        """Convert lazily to coding_harness.contracts.MutantResult for Phase 2 integration."""
        from coding_harness.contracts import MutantResult as HarnessMutantResult

        return HarnessMutantResult(
            mutant_id=self.mutant_id,
            file_path=self.file_path,
            line_no=self.line_no,
            operator=self.operator,
            status=self.status,
            error_message=self.error_excerpt,
        )


@dataclass
class DiffMutationReport:
    """Aggregated diff-scoped mutation testing report and gate decision."""

    total_mutants: int
    killed: int
    survived: int
    timed_out: int
    equivalent_skipped: int
    score: float
    threshold: float
    min_mutants_for_gate: int
    gate_enforced: bool
    passed: bool
    results: list[MutantResult]
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this mutation report and nested mutant results to a dictionary."""
        return asdict(self)

    def to_harness_report(self) -> HarnessMutationReport:
        """Convert lazily to coding_harness.contracts.MutationReport for Phase 2 integration."""
        from coding_harness.contracts import MutationReport as HarnessMutationReport

        return HarnessMutationReport(
            total_mutants=self.total_mutants,
            killed_mutants=self.killed,
            survived_mutants=self.survived,
            timeout_mutants=self.timed_out,
            score=self.score,
            results=[r.to_harness_result() for r in self.results],
            gate_enforced=self.gate_enforced,
            passed=self.passed,
            threshold=self.threshold,
        )


@dataclass
class AdversarialFinding:
    """Structured defect hypothesis produced by an isolated adversarial critic lens."""

    id: str
    lens: AdversarialLens
    file: str
    line_start: int
    line_end: int
    severity: FindingSeverity
    confidence: float
    title: str
    repro_hypothesis: str
    why_tests_missed_it: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this finding to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class JudgeVerdict:
    """Clean-room skeptical judge and red-test outcome for a single finding."""

    finding: AdversarialFinding
    status: JudgeStatus
    skeptical_reason: str
    repro_test_code: str | None = None
    pytest_output: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verdict and its finding to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class BotVerificationReport:
    """Top-level report returned by bot verification gates."""

    mode: VerificationMode
    passed: bool
    fast_gate_ok: bool
    mutation_report: DiffMutationReport | None
    judge_verdicts: list[JudgeVerdict]
    blocking_reasons: list[str]
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this verification report to a JSON-compatible dictionary."""
        return asdict(self)


def _require_nonempty_str(data: dict[str, Any], key: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{key} must be a non-empty string (got {val!r})")
    return val


def _require_line_int(data: dict[str, Any], key: str) -> int:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{key} must be an int >= 1 (got {val!r})")
    return val


def validate_adversarial_finding(data: Any) -> AdversarialFinding:
    """Validate untrusted critic JSON and build a typed AdversarialFinding."""
    if not isinstance(data, dict):
        raise ValueError(f"finding must be a dict (got {type(data).__name__})")

    finding_id = _require_nonempty_str(data, "id")
    lens = data.get("lens")
    if lens not in _VALID_LENSES:
        raise ValueError(f"lens must be one of {sorted(_VALID_LENSES)} (got {lens!r})")

    file_path = _require_nonempty_str(data, "file")
    line_start = _require_line_int(data, "line_start")
    line_end = _require_line_int(data, "line_end")
    if line_end < line_start:
        raise ValueError(f"line_end ({line_end}) must be >= line_start ({line_start})")

    severity = data.get("severity")
    if severity not in _VALID_SEVERITIES:
        raise ValueError(f"severity must be one of {sorted(_VALID_SEVERITIES)} (got {severity!r})")

    raw_confidence = data.get("confidence")
    if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, int | float):
        raise ValueError(f"confidence must be a finite float in [0.0, 1.0] (got {raw_confidence!r})")
    confidence = float(raw_confidence)
    if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        raise ValueError(f"confidence must be finite and in [0.0, 1.0] (got {raw_confidence!r})")

    title = _require_nonempty_str(data, "title")
    repro_hypothesis = _require_nonempty_str(data, "repro_hypothesis")
    why_tests_missed_it = _require_nonempty_str(data, "why_tests_missed_it")

    return AdversarialFinding(
        id=finding_id,
        lens=lens,
        file=file_path,
        line_start=line_start,
        line_end=line_end,
        severity=severity,
        confidence=confidence,
        title=title,
        repro_hypothesis=repro_hypothesis,
        why_tests_missed_it=why_tests_missed_it,
    )


def compute_mutation_report(
    results: list[MutantResult],
    threshold: float = 0.80,
    min_mutants_for_gate: int = 5,
    duration_ms: float = 0.0,
) -> DiffMutationReport:
    """Aggregate MutantResult entries into a DiffMutationReport and evaluate its gate."""
    total_mutants = len(results)
    killed = sum(1 for r in results if r.status == "killed")
    survived = sum(1 for r in results if r.status == "survived")
    timed_out = sum(1 for r in results if r.status == "timeout")
    equivalent_skipped = sum(1 for r in results if r.status == "equivalent_skipped")

    effective = total_mutants - equivalent_skipped
    score = (killed + timed_out) / effective if effective > 0 else 0.0
    gate_enforced = effective >= min_mutants_for_gate
    passed = (not gate_enforced) or (score >= threshold)

    return DiffMutationReport(
        total_mutants=total_mutants,
        killed=killed,
        survived=survived,
        timed_out=timed_out,
        equivalent_skipped=equivalent_skipped,
        score=score,
        threshold=threshold,
        min_mutants_for_gate=min_mutants_for_gate,
        gate_enforced=gate_enforced,
        passed=passed,
        results=list(results),
        duration_ms=duration_ms,
    )
