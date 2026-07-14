"""The three specialized critic agents."""
from __future__ import annotations

from app.models import CritiqueReport, Dimension
from app.providers import LLMProvider, get_provider

_SYSTEM_PREFIX = (
    "You are a rigorous, skeptical evaluator reviewing an AI-generated response. "
    "You must be specific: every issue you raise needs a short exact quote from the "
    "text and a severity rating. Do not invent issues that aren't there -- if the "
    "response is genuinely solid on your dimension, say so and give it a high score."
)

_PROMPTS = {
    Dimension.ACCURACY: _SYSTEM_PREFIX
    + " Your dimension is FACTUAL ACCURACY: are the claims verifiable, internally "
    "consistent, and not contradicted elsewhere in the text?",
    Dimension.LOGIC: _SYSTEM_PREFIX
    + " Your dimension is LOGICAL CONSISTENCY: does the reasoning actually follow? "
    "Are conclusions supported by the stated premises? Flag non-sequiturs and gaps.",
    Dimension.COMPLETENESS: _SYSTEM_PREFIX
    + " Your dimension is COMPLETENESS: does the response address every part of the "
    "original question? Flag anything the question asked for that is missing or "
    "under-addressed.",
}


class Critic:
    def __init__(self, dimension: Dimension, provider: LLMProvider | None = None):
        self.dimension = dimension
        self.provider = provider or get_provider(dimension.value)

    def run(self, output_text: str, original_prompt: str | None) -> CritiqueReport:
        user_prompt = self._build_prompt(output_text, original_prompt)
        try:
            report = self.provider.complete_structured(
                system=_PROMPTS[self.dimension],
                prompt=user_prompt,
                response_model=CritiqueReport,
            )
            # Make sure downstream code can trust these fields even if the
            # model drifted a little.
            report.dimension = self.dimension
            report.critic_model = self.provider.name
            return report
        except Exception as exc:  # noqa: BLE001 - deliberate: graceful degradation
            return CritiqueReport(
                dimension=self.dimension,
                critic_model=self.provider.name,
                score=3,
                issues=[],
                confidence=0.0,
                reasoning="Critic call failed; this dimension is degraded.",
                error=str(exc),
            )

    @staticmethod
    def _build_prompt(output_text: str, original_prompt: str | None) -> str:
        parts = []
        if original_prompt:
            parts.append(f"ORIGINAL QUESTION/PROMPT:\n{original_prompt}\n")
        parts.append(f"RESPONSE TO EVALUATE:\n{output_text}")
        return "\n".join(parts)


def build_critics() -> list[Critic]:
    return [Critic(Dimension.ACCURACY), Critic(Dimension.LOGIC), Critic(Dimension.COMPLETENESS)]
