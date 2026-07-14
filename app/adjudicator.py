"""The adjudicator: weighs critic evidence and produces the final Verdict."""
from __future__ import annotations

from app.models import (
    ConfirmedIssue,
    CritiqueReport,
    Dimension,
    DismissedFlag,
    Disagreement,
    Verdict,
)
from app.providers import LLMProvider, get_provider

_SYSTEM = (
    "You are the adjudicator in a multi-critic evaluation pipeline. You receive the "
    "original AI output plus reports from an accuracy critic, a logic critic, and a "
    "completeness critic, along with a list of detected disagreements between them. "
    "Reason through each disagreement explicitly: for factual disputes try to verify "
    "the claim yourself; for logic disputes trace the reasoning chain step by step; "
    "for completeness disputes re-read what the original question actually required. "
    "Then produce one final, well-calibrated verdict. Confirm issues you believe are "
    "real (with your own supporting evidence) and explicitly dismiss flags you "
    "believe are false positives (with your reasoning). Be decisive."
)


class Adjudicator:
    def __init__(self, provider: LLMProvider | None = None):
        self.provider = provider or get_provider("adjudicator")

    def adjudicate(
        self,
        output_text: str,
        original_prompt: str | None,
        reports: list[CritiqueReport],
        disagreements: list[Disagreement],
        degraded: list[Dimension],
    ) -> Verdict:
        prompt = self._build_prompt(output_text, original_prompt, reports, disagreements)
        try:
            verdict = self.provider.complete_structured(
                system=_SYSTEM, prompt=prompt, response_model=Verdict
            )
        except Exception as exc:  # noqa: BLE001
            verdict = self._fallback_verdict(reports, error=str(exc))

        verdict.critic_reports = reports
        verdict.disagreements = disagreements
        verdict.degraded_dimensions = degraded
        # Backfill confirmed/dismissed if the model didn't populate them
        # (mock provider / weaker models sometimes skip optional lists).
        if not verdict.confirmed_issues:
            verdict.confirmed_issues = self._auto_confirm(reports)
        return verdict

    @staticmethod
    def _auto_confirm(reports: list[CritiqueReport]) -> list[ConfirmedIssue]:
        out = []
        for r in reports:
            for i in r.issues:
                if i.severity.weight >= 2:
                    out.append(
                        ConfirmedIssue(
                            quote=i.quote,
                            problem=i.problem,
                            severity=i.severity,
                            evidence=f"Flagged by {r.dimension.value} critic (confidence {r.confidence}).",
                        )
                    )
        return out

    @staticmethod
    def _fallback_verdict(reports: list[CritiqueReport], error: str) -> Verdict:
        valid = [r for r in reports if not r.error]
        avg = sum(r.score for r in valid) / len(valid) if valid else 3
        return Verdict(
            overall_score=round(avg * 2, 1),
            confidence=0.3,
            summary=f"Adjudicator call failed ({error}); falling back to averaged critic scores.",
        )

    @staticmethod
    def _build_prompt(
        output_text: str,
        original_prompt: str | None,
        reports: list[CritiqueReport],
        disagreements: list[Disagreement],
    ) -> str:
        lines = []
        if original_prompt:
            lines.append(f"ORIGINAL QUESTION:\n{original_prompt}\n")
        lines.append(f"OUTPUT BEING EVALUATED:\n{output_text}\n")
        lines.append("CRITIC REPORTS:")
        for r in reports:
            lines.append(
                f"- [{r.dimension.value}] model={r.critic_model} score={r.score}/5 "
                f"confidence={r.confidence} reasoning={r.reasoning}"
            )
            for i in r.issues:
                lines.append(f"    issue: '{i.quote}' -- {i.problem} (severity={i.severity.value})")
        lines.append("\nDETECTED DISAGREEMENTS:")
        if disagreements:
            for d in disagreements:
                lines.append(f"- ({d.kind}) {d.description}")
        else:
            lines.append("- none")
        return "\n".join(lines)
