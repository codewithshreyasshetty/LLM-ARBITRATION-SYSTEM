"""Pydantic data models shared across the arbitration pipeline."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class Dimension(str, Enum):
    ACCURACY = "accuracy"
    LOGIC = "logic"
    COMPLETENESS = "completeness"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def weight(self) -> int:
        return {"low": 1, "medium": 2, "high": 3, "critical": 4}[self.value]


class Issue(BaseModel):
    """A single problem flagged by a critic."""

    quote: str = Field(..., description="Exact short quote from the original output that the issue refers to")
    problem: str = Field(..., description="Description of what is wrong")
    severity: Severity = Field(..., description="How serious the issue is")


class CritiqueReport(BaseModel):
    """Structured output returned by every critic agent."""

    dimension: Dimension
    critic_model: str = Field(..., description="Name/identifier of the model that produced this critique")
    score: int = Field(..., ge=1, le=5, description="1 (very poor) to 5 (excellent) on this dimension")
    issues: List[Issue] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0, description="Critic's confidence in its own assessment")
    reasoning: str = Field(..., description="Brief explanation of the score")
    error: Optional[str] = Field(default=None, description="Set if the critic call failed / degraded")


class Disagreement(BaseModel):
    """A detected conflict between two or more critic reports."""

    kind: str = Field(..., description="e.g. 'severity_gap', 'unique_issue', 'score_gap'")
    dimensions: List[Dimension]
    description: str


class ConfirmedIssue(BaseModel):
    quote: str
    problem: str
    severity: Severity
    evidence: str


class DismissedFlag(BaseModel):
    quote: str
    original_critic: Dimension
    reasoning: str


class Verdict(BaseModel):
    """Final synthesized output of the adjudicator."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    overall_score: float = Field(..., ge=1, le=10)
    confidence: float = Field(..., ge=0.0, le=1.0)
    confirmed_issues: List[ConfirmedIssue] = Field(default_factory=list)
    dismissed_flags: List[DismissedFlag] = Field(default_factory=list)
    summary: str
    critic_reports: List[CritiqueReport] = Field(default_factory=list)
    disagreements: List[Disagreement] = Field(default_factory=list)
    degraded_dimensions: List[Dimension] = Field(default_factory=list)


class ArbitrationRequest(BaseModel):
    output_text: str = Field(..., description="The LLM-generated output to evaluate")
    original_prompt: Optional[str] = Field(default=None, description="The prompt/question the output was responding to")


class BatchArbitrationRequest(BaseModel):
    items: List[ArbitrationRequest]
