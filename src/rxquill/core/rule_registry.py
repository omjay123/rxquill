from dataclasses import dataclass

from rxquill.core.data_loader import DataPackLoader


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    name: str
    severity: str
    applicability: str
    detection_method: str
    evidence_required: str
    recommended_action: str
    automation_boundary: str


@dataclass(frozen=True)
class MarketReference:
    market: str
    reference: str
    applicability_gate: str
    source_type: str
    review_boundary: str


class RuleRegistry:
    """Loads generic visual rules and jurisdiction reference gates."""

    def __init__(self, loader: DataPackLoader):
        self.loader = loader
        self.rules = self._load_rules()
        self.market_references = self._load_market_references()
        self.severity_definitions = loader.load_markdown(
            "knowledge_base/rule_catalogue/03_Rule_Catalogue/Severity_Definitions.md"
        )

    def _load_rules(self) -> dict[str, Rule]:
        rows = self.loader.load_csv(
            "knowledge_base/rule_catalogue/03_Rule_Catalogue/rules.csv"
        )
        rules = {}

        for row in rows:
            rule = Rule(
                rule_id=row["rule_id"],
                category=row["category"],
                name=row["rule_name"],
                severity=row["default_severity"],
                applicability=row["applicability"],
                detection_method=row["detection_method"],
                evidence_required=row["evidence_required"],
                recommended_action=row["recommended_action"],
                automation_boundary=row["automation_boundary"],
            )
            if rule.rule_id in rules:
                raise ValueError(f"Duplicate rule ID: {rule.rule_id}")
            rules[rule.rule_id] = rule

        return rules

    def _load_market_references(self) -> list[MarketReference]:
        rows = self.loader.load_csv(
            "knowledge_base/rule_catalogue/03_Rule_Catalogue/applicability_matrix.csv"
        )
        return [
            MarketReference(
                market=row["market"],
                reference=row["reference"],
                applicability_gate=row["applicability_gate"],
                source_type=row["source_type"],
                review_boundary=row["review_boundary"],
            )
            for row in rows
        ]

    def get(self, rule_id: str) -> Rule:
        try:
            return self.rules[rule_id]
        except KeyError as exc:
            raise KeyError(f"Unknown rule ID: {rule_id}") from exc

    def list_rules(self, category: str | None = None) -> list[Rule]:
        rules = list(self.rules.values())
        if category:
            rules = [
                rule for rule in rules
                if rule.category.casefold() == category.casefold()
            ]
        return sorted(rules, key=lambda rule: rule.rule_id)

    def references_for_market(self, market: str) -> list[MarketReference]:
        market = market.upper()
        return [
            reference for reference in self.market_references
            if reference.market.upper() == market
        ]
