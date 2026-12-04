from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


# class ImageQuestionAnswerResult(BaseModel):
#     answer: str
#     status: str | None = None
#     evidence: list[str] = Field(default_factory=list)
#     uncertainties: list[str] = Field(default_factory=list)
#     requires_human_review: bool = False
#
#     @model_validator(mode="before")
#     @classmethod
#     def derive_answer_from_status(cls, data):
#         if isinstance(data, dict) and not data.get("answer"):
#             status = data.get("status")
#             if status:
#                 data = {
#                     **data,
#                     "answer": f"The visual assessment indicates: {status}.",
#                 }
#         return data
class ImageQuestionAnswerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    status: str | None = None
    evidence: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    requires_human_review: bool = False

    @model_validator(mode="before")
    @classmethod
    def derive_answer_from_status(cls, data):
        if isinstance(data, dict) and not data.get("answer"):
            status = data.get("status")
            if status:
                data = {
                    **data,
                    "answer": f"The visual assessment indicates: {status}.",
                }
        return data

class PersonObservation(BaseModel):
    visible_description: str
    possible_role: str | None = None
    role_basis: str | None = None

class ImageUnderstandingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_description: str
    people: list[PersonObservation] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    environment: str
    visible_text: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    answer: str


#
# class ImageUnderstandingResult(BaseModel):
#     scene_description: str
#     people: list[PersonObservation] = Field(default_factory=list)
#     objects: list[str] = Field(default_factory=list)
#     actions: list[str] = Field(default_factory=list)
#     environment: str
#     visible_text: list[str] = Field(default_factory=list)
#     uncertainties: list[str] = Field(default_factory=list)
#     answer: str



class FindingStatus(str, Enum):
    PASS = "PASS"
    POTENTIAL_ISSUE = "POTENTIAL_ISSUE"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    UNABLE_TO_VERIFY = "UNABLE_TO_VERIFY"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class Severity(str, Enum):
    CRITICAL = "Critical"
    MAJOR = "Major"
    WARNING = "Warning"
    ADVISORY = "Advisory"


class EvidenceRegion(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)


class Evidence(BaseModel):
    description: str
    observed_text: str | None = None
    region: EvidenceRegion | None = None
    source: str = "VLM"
    confidence: float | None = Field(default=None, ge=0, le=1)


class Finding(BaseModel):
    rule_id: str
    title: str
    severity: Severity
    status: FindingStatus
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    recommended_action: str | None = None
    requires_human_review: bool = False


class CheckResult(BaseModel):
    check_id: str
    agent: str
    status: FindingStatus
    summary: str
    findings: list[Finding] = Field(default_factory=list)
    model_name: str | None = None
    source_documents: list[str] = Field(default_factory=list)
    completed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class ImageReviewRecord(BaseModel):
    asset_id: str
    image_path: str
    market: str
    language: str
    checks: list[CheckResult] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    human_review_required: bool = True


class AgentExecutionStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"


class AgentExecution(BaseModel):
    agent: str
    status: AgentExecutionStatus
    selected_rule_ids: list[str] = Field(default_factory=list)
    check_id: str | None = None
    message: str | None = None
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    completed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ReportFinding(BaseModel):
    rule_id: str
    category: str
    title: str
    severity: Severity
    status: FindingStatus
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    recommended_action: str | None = None
    requires_human_review: bool = False
    source_documents: list[str] = Field(default_factory=list)


class InspectionSummaryCounts(BaseModel):
    total_findings: int = 0
    passed: int = 0
    potential_issues: int = 0
    needs_human_review: int = 0
    unable_to_verify: int = 0
    not_applicable: int = 0
    critical: int = 0
    major: int = 0
    warning: int = 0
    advisory: int = 0
    checks_succeeded: int = 0
    checks_skipped: int = 0
    checks_failed: int = 0


class InspectionReport(BaseModel):
    report_id: str
    asset_id: str
    image_path: str
    market: str
    language: str
    overall_status: FindingStatus
    human_review_required: bool = True
    summary: str
    findings: list[ReportFinding] = Field(default_factory=list)
    check_results: list[CheckResult] = Field(default_factory=list)
    execution_trace: list[AgentExecution] = Field(default_factory=list)
    summary_counts: InspectionSummaryCounts
    image_understanding: dict[str, Any] = Field(default_factory=dict)
    selected_rule_ids: list[str] = Field(default_factory=list)
    knowledge_references: list[str] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )