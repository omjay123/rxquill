import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rxquill.core.data_loader import DataPackLoader
from rxquill.core.rule_registry import RuleRegistry
from rxquill.core.schemas import (
    CheckResult,
    Evidence,
    Finding,
    FindingStatus,
    Severity,
)
from rxquill.core.skill_registry import SkillRegistry
from rxquill.models.vlm_client import OllamaVLMClient


class MedicalVisualInspectionError(RuntimeError):
    pass


class ModelMedicalFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    status: FindingStatus
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    requires_human_review: bool = False


class ModelMedicalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    findings: list[ModelMedicalFinding]
    limitations: list[str] = Field(default_factory=list)
    requires_human_review: bool = False


class MedicalVisualInspectionAgent:
    SKILL_ID = "SKILL_MEDICAL_VISUAL_VERIFICATION"
    RULE_CATEGORY = "Medical visual"
    AGENT_NAME = "medical_visual_inspection"

    REFERENCE_PATH = Path(
        "data/healthvision_v1_2/knowledge_base/01_Knowledge_Base/"
        "medical_visual_reference/Synthetic_Visual_Reference_Cards.md"
    )

    def __init__(
        self,
        vlm_client: OllamaVLMClient | None = None,
        skill_registry: SkillRegistry | None = None,
        rule_registry: RuleRegistry | None = None,
        loader: DataPackLoader | None = None,
    ):
        self.loader = loader or DataPackLoader()
        self.vlm = vlm_client or OllamaVLMClient()
        self.skills = skill_registry or SkillRegistry(self.loader)
        self.rules = rule_registry or RuleRegistry(self.loader)

    def run(
        self,
        image_path: str,
        rule_ids: list[str] | tuple[str, ...] | None = None,
    ) -> CheckResult:
        image = Path(image_path).expanduser().resolve()

        if not image.is_file():
            raise FileNotFoundError(f"Image not found: {image}")

        reference_path = self.REFERENCE_PATH

        if not reference_path.is_file():
            raise MedicalVisualInspectionError(
                f"Medical reference cards not found: "
                f"{reference_path.resolve()}"
            )

        available_rules = self.rules.list_rules(self.RULE_CATEGORY)
        rules_by_id = {
            rule.rule_id: rule for rule in available_rules
        }

        selected_ids = (
            list(rule_ids)
            if rule_ids is not None
            else [rule.rule_id for rule in available_rules]
        )

        if len(selected_ids) != len(set(selected_ids)):
            raise MedicalVisualInspectionError(
                "Duplicate medical rule IDs were supplied."
            )

        unknown_ids = set(selected_ids) - set(rules_by_id)

        if unknown_ids:
            raise MedicalVisualInspectionError(
                f"Unknown medical rule IDs: {sorted(unknown_ids)}"
            )

        if not selected_ids:
            return CheckResult(
                check_id="MEDICAL-VISUAL-INSPECTION",
                agent=self.AGENT_NAME,
                status=FindingStatus.NOT_APPLICABLE,
                summary="No medical visual inspection rules were selected.",
                model_name=self.vlm.model,
                metadata={"selected_rule_ids": []},
            )

        selected_rules = [
            rules_by_id[rule_id] for rule_id in selected_ids
        ]

        try:
            skill = self.skills.get(self.SKILL_ID)
        except KeyError as exc:
            raise MedicalVisualInspectionError(
                f"Required skill not found: {self.SKILL_ID}"
            ) from exc

        references = reference_path.read_text(encoding="utf-8")

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            skill_instructions=skill.instructions,
            references=references,
            selected_rules=selected_rules,
        )

        try:
            raw_response = self.vlm.analyze(
                image_path=str(image),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
            )

            parsed = self.vlm.parse_json(raw_response)
            model_result = ModelMedicalResponse.model_validate(parsed)

            findings = self._build_findings(
                model_result=model_result,
                selected_rules=selected_rules,
            )

            status = self._aggregate_status(findings)

            return CheckResult(
                check_id="MEDICAL-VISUAL-INSPECTION",
                agent=self.AGENT_NAME,
                status=status,
                summary=model_result.summary,
                findings=findings,
                model_name=self.vlm.model,
                source_documents=[
                    str(skill.path),
                    str(reference_path),
                    "knowledge_base/rule_catalogue/03_Rule_Catalogue/rules.csv",
                ],
                metadata={
                    "image_path": str(image),
                    "selected_rule_ids": selected_ids,
                    "limitations": model_result.limitations,
                    "requires_human_review": (
                        model_result.requires_human_review
                        or any(
                            finding.requires_human_review
                            for finding in findings
                        )
                    ),
                    "reference_type": "Synthetic benchmark specifications",
                },
            )

        except ValidationError as exc:
            raise MedicalVisualInspectionError(
                f"Invalid medical inspection response: {exc}"
            ) from exc
        except MedicalVisualInspectionError:
            raise
        except Exception as exc:
            raise MedicalVisualInspectionError(
                f"Medical visual inspection failed: {exc}"
            ) from exc

    @staticmethod
    def _build_system_prompt() -> str:
        return """
You are the Medical Visual Inspection Agent for HealthVision AI.

Your task is reference-constrained visual verification, not diagnosis.

Inspect the supplied image using only the supplied reference cards
and visible image evidence.

Assess every selected rule independently. Return exactly one finding
for every selected rule ID.

Mandatory boundaries:

1. Never diagnose a person or infer a medical condition.
2. Never claim that a medical procedure or treatment is effective.
3. Never infer consent, identity, diagnosis or clinical outcome.
4. Never declare anatomy correct without an explicit trusted diagram
   or reference key.
5. Never report a component as missing if cropping or occlusion could
   explain its absence.
6. Distinguish visible absence from inability to verify.
7. Do not invent reference details or evidence.
8. Treat the supplied cards as simplified synthetic benchmark
   specifications, not clinical training material.

Status guidance:

- PASS: the selected visual criterion is sufficiently visible and
  consistent with the supplied reference.
- POTENTIAL_ISSUE: visible evidence suggests a mismatch.
- NEEDS_HUMAN_REVIEW: a qualified reviewer must resolve the finding.
- UNABLE_TO_VERIFY: the image or reference is insufficient.
- NOT_APPLICABLE: the selected rule clearly does not apply.

For HV-MED-001:
Compare required components only when the relevant object is
sufficiently visible. A cropped or occluded component is not
automatically missing.

For HV-MED-002:
Compare anatomy and orientation only against an explicit reference.
If the reference or diagram key is absent, return UNABLE_TO_VERIFY.

For HV-MED-003:
Assess whether the visible scene is consistent with the supplied
scene context. Do not infer hidden clinical facts.

For HV-MED-004:
Identify clinical details that cannot be established from the image
or available reference. Do not manufacture a clinical conclusion.

Evidence requirements:
- Describe only visible image details.
- Quote visible text only if readable.
- Include a normalized region only when it can be estimated reliably.
- Coordinates must be between 0 and 1.
- Mark uncertainty explicitly.
- Never turn uncertainty into PASS.

Return one JSON object only, without Markdown fences:

{
  "summary": "Short inspection summary",
  "findings": [
    {
      "rule_id": "HV-MED-001",
      "status": "PASS",
      "explanation": "Evidence-based explanation",
      "evidence": [
        {
          "description": "Visible component evidence",
          "observed_text": null,
          "region": null,
          "confidence": 0.9
        }
      ],
      "requires_human_review": false
    }
  ],
  "limitations": [],
  "requires_human_review": false
}

Return one finding for every selected rule ID.
Do not add unselected rule IDs.
"""

    @staticmethod
    def _build_user_prompt(
        skill_instructions: str,
        references: str,
        selected_rules: list,
    ) -> str:
        rules_payload = [
            {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "applicability": rule.applicability,
                "severity": rule.severity,
                "evidence_required": rule.evidence_required,
                "recommended_action": rule.recommended_action,
            }
            for rule in selected_rules
        ]

        return f"""
Apply the following reusable medical visual verification skill:

{skill_instructions}

Supplied synthetic visual reference cards:

{references}

Selected inspection rules:

{json.dumps(rules_payload, ensure_ascii=False, indent=2)}

Use only these references and the supplied image.

Remember:
- Cropping does not prove that a component is missing.
- Anatomy cannot be validated without an explicit reference key.
- A still image cannot establish handwashing duration or
  microbiological effectiveness.
- A consultation image does not establish diagnosis or consent.
- A monitor or device reading must not be assumed clinically correct.

Return one finding for each selected rule ID.
"""

    @staticmethod
    def _build_findings(
        model_result: ModelMedicalResponse,
        selected_rules: list,
    ) -> list[Finding]:
        selected_by_id = {
            rule.rule_id: rule for rule in selected_rules
        }

        returned_ids = [
            item.rule_id for item in model_result.findings
        ]

        if len(returned_ids) != len(set(returned_ids)):
            raise MedicalVisualInspectionError(
                "The model returned duplicate medical rule findings."
            )

        unknown_ids = set(returned_ids) - set(selected_by_id)

        if unknown_ids:
            raise MedicalVisualInspectionError(
                "The model returned unselected medical rule IDs: "
                f"{sorted(unknown_ids)}"
            )

        findings_by_id = {
            item.rule_id: item for item in model_result.findings
        }

        findings = []

        for rule in selected_rules:
            model_finding = findings_by_id.get(rule.rule_id)

            if model_finding is None:
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        title=rule.name,
                        severity=Severity(rule.severity),
                        status=FindingStatus.UNABLE_TO_VERIFY,
                        explanation=(
                            "The model did not return an assessment "
                            "for this selected medical rule."
                        ),
                        recommended_action=rule.recommended_action,
                        requires_human_review=True,
                    )
                )
                continue

            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    title=rule.name,
                    severity=Severity(rule.severity),
                    status=model_finding.status,
                    explanation=model_finding.explanation,
                    evidence=model_finding.evidence,
                    recommended_action=rule.recommended_action,
                    requires_human_review=(
                        model_result.requires_human_review
                        or model_finding.requires_human_review
                        or model_finding.status in {
                            FindingStatus.POTENTIAL_ISSUE,
                            FindingStatus.NEEDS_HUMAN_REVIEW,
                            FindingStatus.UNABLE_TO_VERIFY,
                        }
                    ),
                )
            )

        return findings

    @staticmethod
    def _aggregate_status(
        findings: list[Finding],
    ) -> FindingStatus:
        statuses = {finding.status for finding in findings}

        if FindingStatus.POTENTIAL_ISSUE in statuses:
            return FindingStatus.POTENTIAL_ISSUE

        if FindingStatus.NEEDS_HUMAN_REVIEW in statuses:
            return FindingStatus.NEEDS_HUMAN_REVIEW

        if FindingStatus.UNABLE_TO_VERIFY in statuses:
            return FindingStatus.UNABLE_TO_VERIFY

        if statuses == {FindingStatus.NOT_APPLICABLE}:
            return FindingStatus.NOT_APPLICABLE

        return FindingStatus.PASS
