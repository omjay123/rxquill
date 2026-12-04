import json
from typing import Any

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


class TextInspectionError(RuntimeError):
    pass


class ModelTextFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    status: FindingStatus
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    requires_human_review: bool = False


class ModelTextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    findings: list[ModelTextFinding]
    uncertainties: list[str] = Field(default_factory=list)


class TextInspectionAgent:
    SKILL_ID = "SKILL_OCR_TEXT_QUALITY"
    RULE_CATEGORY = "Text"
    AGENT_NAME = "text_inspection"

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
        expected_language: str | None = None,
        approved_copy: str | None = None,
    ) -> CheckResult:
        from pathlib import Path

        path = Path(image_path).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        available_rules = self.rules.list_rules(self.RULE_CATEGORY)
        available_by_id = {
            rule.rule_id: rule for rule in available_rules
        }

        selected_ids = (
            list(rule_ids)
            if rule_ids is not None
            else [rule.rule_id for rule in available_rules]
        )

        if len(selected_ids) != len(set(selected_ids)):
            raise TextInspectionError(
                "Duplicate rule IDs were supplied to the text inspector."
            )

        unknown_ids = set(selected_ids) - set(available_by_id)
        if unknown_ids:
            raise TextInspectionError(
                f"Unknown text rule IDs: {sorted(unknown_ids)}"
            )

        if not selected_ids:
            return CheckResult(
                check_id="TEXT-INSPECTION",
                agent=self.AGENT_NAME,
                status=FindingStatus.NOT_APPLICABLE,
                summary="No text inspection rules were selected.",
                model_name=self.vlm.model,
                metadata={"selected_rule_ids": []},
            )

        selected_rules = [
            available_by_id[rule_id] for rule_id in selected_ids
        ]

        try:
            skill = self.skills.get(self.SKILL_ID)
        except KeyError as exc:
            raise TextInspectionError(
                f"Required skill not found: {self.SKILL_ID}"
            ) from exc

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            skill_instructions=skill.instructions,
            selected_rules=selected_rules,
            expected_language=expected_language,
            approved_copy=approved_copy,
        )

        try:
            raw_response = self.vlm.analyze(
                image_path=str(path),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
            )

            parsed = self.vlm.parse_json(raw_response)
            model_result = ModelTextResponse.model_validate(parsed)

            findings = self._build_findings(
                model_result=model_result,
                selected_rules=selected_rules,
            )

            status = self._aggregate_status(findings)

            return CheckResult(
                check_id="TEXT-INSPECTION",
                agent=self.AGENT_NAME,
                status=status,
                summary=model_result.summary,
                findings=findings,
                model_name=self.vlm.model,
                source_documents=[
                    str(skill.path),
                    "knowledge_base/rule_catalogue/03_Rule_Catalogue/rules.csv",
                ],
                metadata={
                    "image_path": str(path),
                    "selected_rule_ids": selected_ids,
                    "expected_language": expected_language,
                    "approved_copy_provided": approved_copy is not None,
                    "uncertainties": model_result.uncertainties,
                },
            )

        except ValidationError as exc:
            raise TextInspectionError(
                f"Invalid text inspection response: {exc}"
            ) from exc
        except TextInspectionError:
            raise
        except Exception as exc:
            raise TextInspectionError(
                f"Text inspection failed: {exc}"
            ) from exc

    @staticmethod
    def _build_system_prompt() -> str:
        return """
You are the Text Inspection Agent for HealthVision AI.

Inspect visible text in the supplied image using only visual evidence.

Assess every supplied rule independently. Return exactly one finding
for every supplied rule ID. Do not invent rule IDs.

For each finding:
- Use PASS only when the image provides sufficient evidence that the
  rule is satisfied.
- Use POTENTIAL_ISSUE when visible evidence suggests a problem.
- Use UNABLE_TO_VERIFY when the text or relevant detail cannot be
  reliably inspected.
- Use NOT_APPLICABLE only when the rule clearly does not apply.
- Use NEEDS_HUMAN_REVIEW when a human must resolve the assessment.
- Never convert uncertainty into PASS.
- Never claim legal, medical or regulatory compliance.
- Do not invent text that is not legible in the image.
- Quote observed text only when it is sufficiently readable.
- Provide evidence descriptions grounded in visible image content.
- Provide normalized evidence regions only when their location can
  be estimated reliably. Coordinates must be between 0 and 1.
- Do not infer missing approved copy.
- If approved copy is supplied, compare visible wording against it
  without assuming that visually similar wording is identical.

Return one JSON object only, with this structure:

{
  "summary": "Short summary of the text inspection",
  "findings": [
    {
      "rule_id": "HV-TXT-001",
      "status": "PASS",
      "explanation": "Evidence-based explanation",
      "evidence": [
        {
          "description": "Visible text evidence",
          "observed_text": "Readable text or null",
          "region": {
            "x": 0.1,
            "y": 0.2,
            "width": 0.3,
            "height": 0.1
          },
          "confidence": 0.9
        }
      ],
      "requires_human_review": false
    }
  ],
  "uncertainties": []
}

Use null for unavailable observed_text or region.
Return all required fields. Do not include Markdown fences.
"""

    @staticmethod
    def _build_user_prompt(
        skill_instructions: str,
        selected_rules: list,
        expected_language: str | None,
        approved_copy: str | None,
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
Apply these reusable text inspection skill instructions:

{skill_instructions}

Inspection context:
Expected language: {expected_language or "Not supplied"}

Approved copy:
{approved_copy or "Not supplied"}

Assess these selected rules. Return one finding for every rule ID:

{json.dumps(rules_payload, ensure_ascii=False, indent=2)}

Inspect the supplied image. Do not assume text is readable merely
because it appears to contain text.
"""

    @staticmethod
    def _build_findings(
        model_result: ModelTextResponse,
        selected_rules: list,
    ) -> list[Finding]:
        selected_by_id = {
            rule.rule_id: rule for rule in selected_rules
        }

        returned_ids = [
            item.rule_id for item in model_result.findings
        ]

        if len(returned_ids) != len(set(returned_ids)):
            raise TextInspectionError(
                "The model returned duplicate rule findings."
            )

        unknown_ids = set(returned_ids) - set(selected_by_id)
        if unknown_ids:
            raise TextInspectionError(
                f"The model returned unselected rule IDs: {sorted(unknown_ids)}"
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
                            "The model did not return an assessment for "
                            "this selected rule."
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
                        model_finding.requires_human_review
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
