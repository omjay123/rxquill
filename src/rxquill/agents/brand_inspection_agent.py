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


class BrandInspectionError(RuntimeError):
    pass


class ModelBrandFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    status: FindingStatus
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    requires_human_review: bool = False


class ModelBrandResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    findings: list[ModelBrandFinding]
    limitations: list[str] = Field(default_factory=list)


class BrandInspectionAgent:
    SKILL_ID = "SKILL_BRAND_REVIEW"
    RULE_CATEGORY = "Brand"
    AGENT_NAME = "brand_inspection"

    GUIDE_PATH = Path(
        "data/healthvision_v1_2/knowledge_base/01_Knowledge_Base/"
        "synthetic_brand_guidelines/Auralis_Care_Brand_Guide.md"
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

        guide_path = self.GUIDE_PATH
        if not guide_path.is_file():
            raise BrandInspectionError(
                f"Brand guide not found: {guide_path.resolve()}"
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
            raise BrandInspectionError(
                "Duplicate rule IDs were supplied to brand inspection."
            )

        unknown_ids = set(selected_ids) - set(rules_by_id)
        if unknown_ids:
            raise BrandInspectionError(
                f"Unknown brand rule IDs: {sorted(unknown_ids)}"
            )

        if not selected_ids:
            return CheckResult(
                check_id="BRAND-INSPECTION",
                agent=self.AGENT_NAME,
                status=FindingStatus.NOT_APPLICABLE,
                summary="No brand inspection rules were selected.",
                model_name=self.vlm.model,
                metadata={"selected_rule_ids": []},
            )

        selected_rules = [
            rules_by_id[rule_id] for rule_id in selected_ids
        ]

        try:
            skill = self.skills.get(self.SKILL_ID)
        except KeyError as exc:
            raise BrandInspectionError(
                f"Required skill not found: {self.SKILL_ID}"
            ) from exc

        brand_guide = guide_path.read_text(encoding="utf-8")

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            skill_instructions=skill.instructions,
            brand_guide=brand_guide,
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
            model_result = ModelBrandResponse.model_validate(parsed)

            findings = self._build_findings(
                model_result=model_result,
                selected_rules=selected_rules,
            )

            return CheckResult(
                check_id="BRAND-INSPECTION",
                agent=self.AGENT_NAME,
                status=self._aggregate_status(findings),
                summary=model_result.summary,
                findings=findings,
                model_name=self.vlm.model,
                source_documents=[
                    str(skill.path),
                    str(guide_path),
                    "knowledge_base/rule_catalogue/03_Rule_Catalogue/rules.csv",
                ],
                metadata={
                    "image_path": str(image),
                    "selected_rule_ids": selected_ids,
                    "limitations": model_result.limitations,
                    "brand_identity": "Auralis Care (synthetic)",
                },
            )

        except ValidationError as exc:
            raise BrandInspectionError(
                f"Invalid brand inspection response: {exc}"
            ) from exc
        except BrandInspectionError:
            raise
        except Exception as exc:
            raise BrandInspectionError(
                f"Brand inspection failed: {exc}"
            ) from exc

    @staticmethod
    def _build_system_prompt() -> str:
        return """
You are the Brand Inspection Agent for HealthVision AI.

Inspect the supplied image against the supplied synthetic brand guide.
Assess every selected rule independently and return exactly one finding
for every selected rule ID.

General requirements:
- Use only visible image evidence and the supplied brand guide.
- Do not invent a logo, logo mark, wordmark, color value or source.
- Do not claim trademark clearance or ownership.
- Do not claim that a logo is an authentic approved asset unless an
  approved reference asset was supplied for comparison.
- Do not claim exact HEX color matching or a numeric color delta from
  visual reasoning alone.
- You may flag an obvious visual palette inconsistency, but explain
  that the assessment is approximate.
- Do not assume that every image must contain a logo or wordmark.
- Do not treat a logo-like element as unauthorized solely because
  its authorization cannot be established.
- If the image does not provide enough evidence, use UNABLE_TO_VERIFY.
- Use NOT_APPLICABLE only when the rule clearly does not apply.
- Use POTENTIAL_ISSUE for a visible concern, not a proven violation.
- Use NEEDS_HUMAN_REVIEW when an authoritative asset or human decision
  is required.
- Never turn uncertainty into PASS.
- Provide evidence descriptions grounded in visible image content.
- Include normalized evidence regions only when their location can
  be estimated reliably. Coordinates must be between 0 and 1.
- Return one JSON object only. Do not include Markdown fences.

Return this structure:

{
  "summary": "Short brand inspection summary",
  "findings": [
    {
      "rule_id": "HV-BRD-001",
      "status": "PASS",
      "explanation": "Evidence-based explanation",
      "evidence": [
        {
          "description": "Visible wordmark evidence",
          "observed_text": "AURALIS CARE",
          "region": null,
          "confidence": 0.9
        }
      ],
      "requires_human_review": false
    }
  ],
  "limitations": [
    "Exact color values cannot be confirmed from visual reasoning alone."
  ]
}

For every selected rule ID, return one finding. Do not add unselected
rule IDs. Include all required fields.
"""

    @staticmethod
    def _build_user_prompt(
        skill_instructions: str,
        brand_guide: str,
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
Apply these brand review skill instructions:

{skill_instructions}

Authoritative synthetic brand guide for this demo:

{brand_guide}

Assess only these selected rules:

{json.dumps(rules_payload, ensure_ascii=False, indent=2)}

For HV-BRD-001, the configured wordmark placeholder is AURALIS CARE.
Do not invent or expect a separate logo mark.

For HV-BRD-002, compare the overall visible palette with the guide.
Do not report exact color deltas or claim exact HEX matches.

For HV-BRD-003, inspect visible logo or wordmark proportions,
orientation, cropping and clear space. If an original approved asset
is needed to establish integrity, state that limitation.

For HV-BRD-004, identify visible partner-logo-like elements only.
Do not conclude that a partner logo is unauthorized without
authorization records.

Return one finding for each selected rule ID.
"""

    @staticmethod
    def _build_findings(
        model_result: ModelBrandResponse,
        selected_rules: list,
    ) -> list[Finding]:
        selected_by_id = {
            rule.rule_id: rule for rule in selected_rules
        }

        returned_ids = [
            item.rule_id for item in model_result.findings
        ]

        if len(returned_ids) != len(set(returned_ids)):
            raise BrandInspectionError(
                "The model returned duplicate brand rule findings."
            )

        unknown_ids = set(returned_ids) - set(selected_by_id)
        if unknown_ids:
            raise BrandInspectionError(
                "The model returned unselected brand rule IDs: "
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
                            "for this selected brand rule."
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
