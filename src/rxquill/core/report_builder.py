from collections import Counter
from pathlib import Path
from uuid import uuid4

from rxquill.core.data_loader import DataPackLoader
from rxquill.core.inspection_plan import InspectionPlan
from rxquill.core.rule_registry import RuleRegistry
from rxquill.core.schemas import (
    AgentExecution,
    AgentExecutionStatus,
    CheckResult,
    Evidence,
    FindingStatus,
    InspectionReport,
    InspectionSummaryCounts,
    ReportFinding,
)


class InspectionReportBuilder:
    CATEGORY_PREFIXES = (
        ("HV-TXT-", "Text"),
        ("HV-VIS-", "Visual"),
        ("HV-MED-", "Medical visual"),
        ("HV-BRD-", "Brand"),
        ("HV-LOC-", "Localization"),
        ("HV-MSG-", "Message"),
        ("HV-ACC-", "Accessibility"),
        ("HV-PRV-", "Privacy"),
        ("HV-REG-", "Market scope"),
        ("HV-REV-", "Workflow"),
    )

    def __init__(self, rule_registry: RuleRegistry | None = None):
        self.rules = rule_registry or RuleRegistry(DataPackLoader())

    def build(
        self,
        image_path: str,
        plan: InspectionPlan,
        check_results: list[CheckResult],
        execution_trace: list[AgentExecution],
        image_understanding: dict | None = None,
    ) -> InspectionReport:
        findings = self._collect_findings(check_results)
        findings = self._add_unverified_selected_rules(
            findings,
            plan,
            check_results,
        )

        counts = self._build_counts(findings, execution_trace)
        overall_status = self._aggregate_status(findings, execution_trace)

        knowledge_references = [
            reference.path for reference in plan.knowledge_references
        ]

        for check in check_results:
            knowledge_references.extend(check.source_documents)

        knowledge_references = list(dict.fromkeys(knowledge_references))

        failed_agents = [
            item.agent
            for item in execution_trace
            if item.status == AgentExecutionStatus.FAILED
        ]

        summary = self._build_summary(
            overall_status,
            counts,
            failed_agents,
        )

        return InspectionReport(
            report_id=f"RPT-{uuid4().hex[:12].upper()}",
            asset_id=self._build_asset_id(image_path),
            image_path=str(Path(image_path).expanduser().resolve()),
            market=plan.market,
            language=plan.language,
            overall_status=overall_status,
            human_review_required=True,
            summary=summary,
            findings=findings,
            check_results=check_results,
            execution_trace=execution_trace,
            summary_counts=counts,
            image_understanding=image_understanding or {},
            selected_rule_ids=list(plan.selected_rule_ids),
            knowledge_references=knowledge_references,
        )

    @classmethod
    def _collect_findings(
        cls,
        check_results: list[CheckResult],
    ) -> list[ReportFinding]:
        findings = []

        for check in check_results:
            for finding in check.findings:
                findings.append(
                    ReportFinding(
                        rule_id=finding.rule_id,
                        category=cls._category_for_rule(finding.rule_id),
                        title=finding.title,
                        severity=finding.severity,
                        status=finding.status,
                        explanation=finding.explanation,
                        evidence=finding.evidence,
                        recommended_action=finding.recommended_action,
                        requires_human_review=(
                            finding.requires_human_review
                            or finding.status in {
                                FindingStatus.POTENTIAL_ISSUE,
                                FindingStatus.NEEDS_HUMAN_REVIEW,
                                FindingStatus.UNABLE_TO_VERIFY,
                            }
                        ),
                        source_documents=check.source_documents,
                    )
                )

        return findings

    def _add_unverified_selected_rules(
        self,
        findings: list[ReportFinding],
        plan: InspectionPlan,
        check_results: list[CheckResult],
    ) -> list[ReportFinding]:
        reported_ids = {finding.rule_id for finding in findings}
        result = list(findings)

        failed_agents = {
            item.agent
            for item in check_results
        }

        for rule_id in plan.selected_rule_ids:
            if rule_id in reported_ids:
                continue

            rule = self.rules.get(rule_id)

            result.append(
                ReportFinding(
                    rule_id=rule.rule_id,
                    category=rule.category,
                    title=rule.name,
                    severity=rule.severity,
                    status=FindingStatus.UNABLE_TO_VERIFY,
                    explanation=(
                        "No inspection finding was produced for this "
                        "selected rule. The applicable inspection may "
                        "not yet be implemented or may not have completed."
                    ),
                    recommended_action=rule.recommended_action,
                    requires_human_review=True,
                    source_documents=[
                        "knowledge_base/rule_catalogue/03_Rule_Catalogue/rules.csv"
                    ],
                )
            )

        return result

    @classmethod
    def _category_for_rule(cls, rule_id: str) -> str:
        for prefix, category in cls.CATEGORY_PREFIXES:
            if rule_id.startswith(prefix):
                return category
        return "Other"

    @staticmethod
    def _aggregate_status(
        findings: list[ReportFinding],
        execution_trace: list[AgentExecution],
    ) -> FindingStatus:
        if any(
            item.status == AgentExecutionStatus.FAILED
            for item in execution_trace
        ):
            return FindingStatus.UNABLE_TO_VERIFY

        statuses = {finding.status for finding in findings}

        if FindingStatus.POTENTIAL_ISSUE in statuses:
            return FindingStatus.POTENTIAL_ISSUE

        if FindingStatus.NEEDS_HUMAN_REVIEW in statuses:
            return FindingStatus.NEEDS_HUMAN_REVIEW

        if FindingStatus.UNABLE_TO_VERIFY in statuses:
            return FindingStatus.UNABLE_TO_VERIFY

        if not statuses or statuses == {FindingStatus.NOT_APPLICABLE}:
            return FindingStatus.NOT_APPLICABLE

        return FindingStatus.PASS

    @staticmethod
    def _build_counts(
        findings: list[ReportFinding],
        execution_trace: list[AgentExecution],
    ) -> InspectionSummaryCounts:
        statuses = Counter(finding.status for finding in findings)
        severities = Counter(finding.severity for finding in findings)
        executions = Counter(item.status for item in execution_trace)

        return InspectionSummaryCounts(
            total_findings=len(findings),
            passed=statuses[FindingStatus.PASS],
            potential_issues=statuses[FindingStatus.POTENTIAL_ISSUE],
            needs_human_review=statuses[FindingStatus.NEEDS_HUMAN_REVIEW],
            unable_to_verify=statuses[FindingStatus.UNABLE_TO_VERIFY],
            not_applicable=statuses[FindingStatus.NOT_APPLICABLE],
            critical=severities["Critical"],
            major=severities["Major"],
            warning=severities["Warning"],
            advisory=severities["Advisory"],
            checks_succeeded=executions[AgentExecutionStatus.SUCCEEDED],
            checks_skipped=executions[AgentExecutionStatus.SKIPPED],
            checks_failed=executions[AgentExecutionStatus.FAILED],
        )

    @staticmethod
    def _build_summary(
        overall_status: FindingStatus,
        counts: InspectionSummaryCounts,
        failed_agents: list[str],
    ) -> str:
        parts = [
            f"Inspection status: {overall_status.value}.",
            f"{counts.passed} findings passed.",
            f"{counts.potential_issues} potential issues identified.",
            f"{counts.unable_to_verify} findings could not be verified.",
            f"{counts.needs_human_review} findings require human review.",
        ]

        if failed_agents:
            parts.append("Agents failed: " + ", ".join(failed_agents) + ".")

        parts.append(
            "This is a pre-review assessment and is not a medical, "
            "legal or regulatory approval."
        )

        return " ".join(parts)

    @staticmethod
    def _build_asset_id(image_path: str) -> str:
        return Path(image_path).expanduser().resolve().stem
