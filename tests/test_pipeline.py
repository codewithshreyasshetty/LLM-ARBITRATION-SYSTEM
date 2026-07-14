import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("ARBITRATION_MODE", "mock")

from app.critics import build_critics
from app.disagreement import detect_disagreements
from app.graph import run_arbitration
from app.models import CritiqueReport, Dimension, Issue, Severity


def test_critics_produce_reports():
    critics = build_critics()
    assert {c.dimension for c in critics} == {Dimension.ACCURACY, Dimension.LOGIC, Dimension.COMPLETENESS}
    for c in critics:
        report = c.run("The sky is blue because of Rayleigh scattering.", None)
        assert isinstance(report, CritiqueReport)
        assert 1 <= report.score <= 5


def test_disagreement_detection_finds_score_gap():
    r1 = CritiqueReport(dimension=Dimension.ACCURACY, critic_model="m1", score=5, issues=[], confidence=0.9, reasoning="ok")
    r2 = CritiqueReport(dimension=Dimension.LOGIC, critic_model="m2", score=2, issues=[], confidence=0.9, reasoning="bad")
    disagreements = detect_disagreements([r1, r2])
    assert any(d.kind == "score_gap" for d in disagreements)


def test_disagreement_detection_finds_unique_issue():
    issue = Issue(quote="foo", problem="bar", severity=Severity.HIGH)
    r1 = CritiqueReport(dimension=Dimension.ACCURACY, critic_model="m1", score=2, issues=[issue], confidence=0.9, reasoning="ok")
    r2 = CritiqueReport(dimension=Dimension.LOGIC, critic_model="m2", score=5, issues=[], confidence=0.9, reasoning="ok")
    disagreements = detect_disagreements([r1, r2])
    assert any(d.kind == "unique_issue" for d in disagreements)


def test_full_pipeline_end_to_end():
    verdict = run_arbitration(
        "Paris is the capital of France. It has a population of about 2 million in the city proper.",
        original_prompt="What is the capital of France and how big is it?",
    )
    assert 1 <= verdict.overall_score <= 10
    assert len(verdict.critic_reports) == 3
    assert verdict.summary
