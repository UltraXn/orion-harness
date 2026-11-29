"""ASDD Stage 1: Architectural Elicitation and Decision Arbitration."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Protocol, runtime_checkable

from coding_harness.asdd._llm import call_structured_llm
from coding_harness.asdd.models import Decision

logger = logging.getLogger("orionXn.coding_harness.asdd.elicit")


@runtime_checkable
class DecisionArbiter(Protocol):
    """Protocol for arbitrating architectural questions into decisions."""

    async def decide(self, question: str, options: list[str], context: str) -> Decision:
        """Arbitrate a question choosing one option and providing rationale."""
        ...


class LLMDecisionArbiter:
    """Decision arbiter that uses structured LLM inference to evaluate options."""

    def __init__(
        self,
        run_id: str,
        *,
        system_prompt: str | None = None,
        min_confidence: float = 0.7,
    ) -> None:
        self.run_id = run_id
        self.min_confidence = min_confidence
        self.system_prompt = system_prompt or (
            "You are a Principal Software Architect arbitrating technical decisions for an "
            "autonomous coding harness. Analyze the question, options, and context. "
            "Select the single best option, justify it with sound rationale, and evaluate your confidence (0.0 to 1.0). "
            'Return JSON matching: {"selected_option": str, "rationale": str, "confidence": float}.'
        )

    async def decide(self, question: str, options: list[str], context: str) -> Decision:
        """Arbitrate a technical question."""
        user_prompt = (
            f"Question: {question}\n"
            f"Options:\n" + "\n".join(f"- {opt}" for opt in options) + "\n\n"
            f"Context:\n{context}\n\n"
            "Respond strictly in JSON format with keys 'selected_option', 'rationale', and 'confidence'."
        )

        decision_id = f"dec-{uuid.uuid4().hex[:8]}"

        try:
            res = await call_structured_llm(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            logger.warning("LLM arbitration failed for question '%s': %s", question, exc)
            return Decision(
                decision_id=decision_id,
                run_id=self.run_id,
                question=question,
                options=options,
                selected_option=options[0] if options else "Unknown",
                rationale=f"LLM arbitration failed ({exc}); flagged for human review.",
                arbiter_status="NEEDS_REVIEW",
                needs_review=True,
            )

        if isinstance(res, dict):
            selected = str(res.get("selected_option") or (options[0] if options else "Unknown"))
            rationale = str(res.get("rationale") or "No rationale provided.")
            confidence = float(res.get("confidence", 0.0))
        else:
            selected = options[0] if options else "Unknown"
            rationale = str(res)
            confidence = 0.0

        needs_review = confidence < self.min_confidence or (options and selected not in options)
        arbiter_status = "NEEDS_REVIEW" if needs_review else "ACCEPTED"

        return Decision(
            decision_id=decision_id,
            run_id=self.run_id,
            question=question,
            options=options,
            selected_option=selected,
            rationale=rationale,
            arbiter_status=arbiter_status,
            needs_review=needs_review,
        )


async def generate_architectural_questions(
    idea: str,
    codebase_context: str,
    *,
    max_questions: int = 5,
) -> list[dict[str, Any]]:
    """Elicit critical architectural and trade-off questions from idea and context."""
    system_prompt = (
        "You are a Lead Software Architect. Given a feature idea and codebase context, "
        "identify between 1 and 5 critical architectural questions or design trade-offs that must be decided "
        "before writing the technical specification. Each question must provide at least 2 distinct options, "
        "the impact of the decision, and contextual rationale. "
        'Return JSON with format: {"questions": [{"question": str, "options": [str, str], "impact": str, "context": str}]}.'
    )

    user_prompt = (
        f"Feature Idea:\n{idea}\n\n"
        f"Codebase Context:\n{codebase_context}\n\n"
        f"Generate at most {max_questions} questions in strict JSON."
    )

    try:
        res = await call_structured_llm(system_prompt=system_prompt, user_prompt=user_prompt)
    except Exception as exc:
        logger.warning("Failed to generate architectural questions via LLM: %s", exc)
        return []

    if isinstance(res, dict):
        raw_questions = res.get("questions") or []
    elif isinstance(res, list):
        raw_questions = res
    else:
        raw_questions = []

    valid_questions: list[dict[str, Any]] = []
    for q in raw_questions:
        if isinstance(q, dict) and q.get("question") and isinstance(q.get("options"), list) and len(q["options"]) >= 2:
            valid_questions.append(
                {
                    "question": str(q["question"]),
                    "options": [str(opt) for opt in q["options"]],
                    "impact": str(q.get("impact", "")),
                    "context": str(q.get("context", "")),
                }
            )

    return valid_questions[:max_questions]


async def elicit_and_arbitrate(
    idea: str,
    codebase_context: str,
    run_id: str,
    arbiter: DecisionArbiter | None = None,
) -> list[Decision]:
    """Orchestrate elicitation of architectural questions and their arbitration."""
    if arbiter is None:
        arbiter = LLMDecisionArbiter(run_id=run_id)

    raw_questions = await generate_architectural_questions(idea, codebase_context)
    decisions: list[Decision] = []

    for item in raw_questions:
        decision = await arbiter.decide(
            question=item["question"],
            options=item["options"],
            context=f"Impact: {item.get('impact', '')}\nContext: {item.get('context', '')}",
        )
        decisions.append(decision)

    return decisions
