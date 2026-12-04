"""Structured results for context-aware image localization QA."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


LocalizationStatus = Literal[
    "PASS",
    "POTENTIAL_ISSUE",
    "NEEDS_HUMAN_REVIEW",
    "UNABLE_TO_VERIFY",
]


class LocalizationFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: Literal[
        "HV-LOC-001",
        "HV-LOC-002",
        "HV-LOC-003",
    ]
    severity: Literal["Critical", "Major", "Warning", "Advisory"]
    status: LocalizationStatus
    title: str
    explanation: str
    evidence: list[str] = Field(default_factory=list)
    recommended_action: str | None = None


class LocalizationComparisonResult(BaseModel):
    """Comparison report; never represents localization approval."""

    model_config = ConfigDict(extra="forbid")

    source_image_path: str
    target_image_path: str
    target_market: str
    target_language: str

    status: LocalizationStatus
    summary: str
    translation_assessment: str
    invariant_assessment: str

    findings: list[LocalizationFinding] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    requires_human_review: Literal[True] = True
