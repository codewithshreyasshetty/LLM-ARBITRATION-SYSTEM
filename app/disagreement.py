"""Compares critic reports and flags interesting disagreements."""
from __future__ import annotations

from itertools import combinations

from app.models import CritiqueReport, Disagreement


def detect_disagreements(reports: list[CritiqueReport]) -> list[Disagreement]:
    disagreements: list[Disagreement] = []

    # 1. Score gaps between critics (on a shared 1-5 scale, a gap of >=2 is notable)
    for a, b in combinations(reports, 2):
        if a.error or b.error:
            continue
        if abs(a.score - b.score) >= 2:
            disagreements.append(
                Disagreement(
                    kind="score_gap",
                    dimensions=[a.dimension, b.dimension],
                    description=(
                        f"{a.dimension.value} critic scored {a.score}/5 while "
                        f"{b.dimension.value} critic scored {b.score}/5 (gap >= 2)."
                    ),
                )
            )

    # 2. Severity gaps on issues that reference overlapping quotes
    for a, b in combinations(reports, 2):
        for ia in a.issues:
            for ib in b.issues:
                if ia.quote.lower() == ib.quote.lower() and abs(ia.severity.weight - ib.severity.weight) >= 2:
                    disagreements.append(
                        Disagreement(
                            kind="severity_gap",
                            dimensions=[a.dimension, b.dimension],
                            description=(
                                f"Both flagged '{ia.quote}' but disagree on severity: "
                                f"{a.dimension.value}={ia.severity.value} vs {b.dimension.value}={ib.severity.value}."
                            ),
                        )
                    )

    # 3. Issues found by only one critic (unique findings)
    all_quotes = {}
    for r in reports:
        for i in r.issues:
            all_quotes.setdefault(i.quote.lower(), []).append(r.dimension)

    for quote, dims in all_quotes.items():
        if len(dims) == 1 and len(reports) > 1:
            disagreements.append(
                Disagreement(
                    kind="unique_issue",
                    dimensions=dims,
                    description=f"Only the {dims[0].value} critic flagged '{quote}'; others missed it.",
                )
            )

    return disagreements


def all_clean(reports: list[CritiqueReport]) -> bool:
    """True if every critic found zero issues and scored >= 4 -- lets the
    graph short-circuit straight to a high-confidence pass."""
    return all((not r.issues) and r.score >= 4 and not r.error for r in reports)
