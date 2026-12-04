from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rxquill.core.data_loader import DataPackLoader
from rxquill.core.market_selector import MarketSelector
from rxquill.core.rule_registry import Rule, RuleRegistry
from rxquill.core.skill_registry import AgentSkill, SkillRegistry


@dataclass(frozen=True)
class InspectionContext:
    market: str
    language: Optional[str] = None
    image_family: Optional[str] = None

    visible_text: Optional[bool] = None
    text_required: bool = False
    essential_text: bool = False

    brand_guided: bool = False
    localized: bool = False

    clinical_scene: bool = False
    reference_constrained: bool = False
    reference_available: bool = False
    anatomy_present: bool = False

    promotional_content: bool = False
    before_after: bool = False
    approved_message_present: bool = False
    health_claim: bool = False

    infographic: bool = False
    uploaded_or_external: bool = False

    product_category_known: bool = False
    device_category_known: bool = False
    purpose_known: bool = False
    audience_known: bool = False
    channel_known: bool = False

    @property
    def market_scope_complete(self) -> bool:
        return all(
            (
                self.product_category_known,
                self.device_category_known,
                self.purpose_known,
                self.audience_known,
                self.channel_known,
            )
        )


@dataclass(frozen=True)
class InspectionStep:
    category: str
    rule_ids: tuple[str, ...]
    conditional_rule_ids: tuple[str, ...]
    skill_ids: tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class KnowledgeReference:
    path: str
    purpose: str


@dataclass(frozen=True)
class InspectionPlan:
    market: str
    language: str
    image_family: Optional[str]
    steps: tuple[InspectionStep, ...]
    selected_rule_ids: tuple[str, ...]
    conditional_rule_ids: tuple[str, ...]
    skills: tuple[AgentSkill, ...]
    knowledge_references: tuple[KnowledgeReference, ...]
    regulatory_references: tuple
    human_review_required: tuple[str, ...]


class InspectionPlanBuilder:
    CATEGORY_ORDER = (
        "Text",
        "Visual",
        "Medical visual",
        "Brand",
        "Localization",
        "Message",
        "Accessibility",
        "Privacy",
        "Market scope",
        "Workflow",
    )

    CATEGORY_SKILLS = {
        "Text": ("SKILL_OCR_TEXT_QUALITY",),
        "Accessibility": ("SKILL_ACCESSIBILITY_REVIEW",),
        "Brand": ("SKILL_BRAND_REVIEW",),
        "Localization": ("SKILL_LOCALIZATION",),
        "Medical visual": ("SKILL_MEDICAL_VISUAL_VERIFICATION",),
        "Market scope": ("SKILL_MARKET_RULE_TRIAGE",),
        "Workflow": ("SKILL_HUMAN_REVIEW_HANDOFF",),
    }

    CATEGORY_RATIONALES = {
        "Text": "Inspect visible text for language, spelling, grammar, legibility and layout.",
        "Visual": "Inspect image quality, artifacts, contrast and framing.",
        "Medical visual": "Inspect clinical objects and visual details against supplied references where available.",
        "Brand": "Compare brand-controlled elements against the supplied brand guidance.",
        "Localization": "Check localized content while preserving medical meaning and approved invariants.",
        "Message": "Check visual implications against the supplied brief and approved message.",
        "Accessibility": "Check accessibility risks in essential text and infographic-like content.",
        "Privacy": "Check uploaded or external images for potentially identifiable patient content.",
        "Market scope": "Identify market-specific reference material and applicability questions; do not infer legal conclusions.",
        "Workflow": "Preserve the human review gate and escalation requirements.",
    }

    KNOWLEDGE_PATHS = {
        "brand": (
            "knowledge_base/01_Knowledge_Base/"
            "synthetic_brand_guidelines/Auralis_Care_Brand_Guide.md",
            "Brand palette, wordmark and visual identity guidance.",
        ),
        "medical": (
            "knowledge_base/01_Knowledge_Base/"
            "medical_visual_reference/Synthetic_Visual_Reference_Cards.md",
            "Synthetic visual reference cards for supported medical objects and scenes.",
        ),
        "localization": (
            "knowledge_base/01_Knowledge_Base/"
            "localization_reference/Context_Aware_Localization_Guide.md",
            "Localization rules and medical-meaning invariants.",
        ),
        "legal_scope": (
            "knowledge_base/references/08_References/Legal_Scope_Notes.md",
            "Scope limitations and human/legal review boundaries.",
        ),
        "severity": (
            "knowledge_base/rule_catalogue/03_Rule_Catalogue/Severity_Definitions.md",
            "Definitions used when reporting finding severity.",
        ),
    }

    def __init__(
        self,
        loader: DataPackLoader,
        rule_registry: RuleRegistry,
        skill_registry: SkillRegistry,
        market_selector: MarketSelector,
    ):
        self.loader = loader
        self.rule_registry = rule_registry
        self.skill_registry = skill_registry
        self.market_selector = market_selector

        available_files = self.loader.list_files("knowledge_base")
        self.available_paths = {
            path.relative_to(self.loader.data_root).as_posix()
            for path in available_files
        }

        self.available_skills = {
            skill.skill_id: skill
            for skill in self.skill_registry.list_skills()
        }

    def build(self, context: InspectionContext) -> InspectionPlan:
        market_selection = self.market_selector.select(
            context.market,
            context.language,
        )

        selected_modes = self._select_rule_modes(context)
        selected_rules = [
            rule
            for rule in market_selection.generic_rules
            if rule.rule_id in selected_modes
        ]

        steps = self._build_steps(selected_rules, selected_modes)
        skill_ids = self._collect_skill_ids(steps)
        skills = tuple(
            self.available_skills[skill_id]
            for skill_id in skill_ids
            if skill_id in self.available_skills
        )

        knowledge_references = self._collect_knowledge_references(
            context,
            selected_rules,
        )

        return InspectionPlan(
            market=market_selection.market,
            language=market_selection.language,
            image_family=context.image_family,
            steps=tuple(steps),
            selected_rule_ids=tuple(
                rule.rule_id for rule in selected_rules
            ),
            conditional_rule_ids=tuple(
                rule.rule_id
                for rule in selected_rules
                if selected_modes[rule.rule_id] == "CONDITIONAL"
            ),
            skills=skills,
            knowledge_references=knowledge_references,
            regulatory_references=market_selection.regulatory_references,
            human_review_required=market_selection.human_review_required,
        )

    def _select_rule_modes(
        self,
        context: InspectionContext,
    ) -> dict[str, str]:
        modes: dict[str, str] = {}

        def add(rule_ids, mode="REQUIRED"):
            for rule_id in rule_ids:
                modes[rule_id] = mode

        add(
            [
                rule.rule_id
                for rule in self.rule_registry.list_rules("Visual")
            ]
        )

        if context.visible_text is not False or context.text_required:
            text_mode = (
                "REQUIRED"
                if context.visible_text is True or context.text_required
                else "CONDITIONAL"
            )
            add(
                [
                    rule.rule_id
                    for rule in self.rule_registry.list_rules("Text")
                ],
                text_mode,
            )

        if context.brand_guided:
            add(
                rule.rule_id
                for rule in self.rule_registry.list_rules("Brand")
            )

        if context.localized:
            add(
                rule.rule_id
                for rule in self.rule_registry.list_rules("Localization")
            )

        if context.reference_constrained:
            add(["HV-MED-001"])

        if context.anatomy_present and context.reference_available:
            add(["HV-MED-002"])

        if context.clinical_scene:
            add(["HV-MED-003"])

        if context.clinical_scene and not context.reference_available:
            add(["HV-MED-004"], "CONDITIONAL")

        if context.promotional_content:
            add(["HV-MSG-001"])

        if context.before_after:
            add(["HV-MSG-002"])

        if context.approved_message_present:
            add(["HV-MSG-003"])

        if context.uploaded_or_external:
            add(["HV-PRV-001"], "CONDITIONAL")

        if context.infographic:
            add(["HV-ACC-001"])

        if context.essential_text:
            add(["HV-ACC-002"])

        if not context.market_scope_complete:
            add(["HV-REG-001"], "CONDITIONAL")

        if context.health_claim:
            add(["HV-REG-002"], "CONDITIONAL")

        add(["HV-REV-001"], "REQUIRED")

        known_rule_ids = {
            rule.rule_id for rule in self.rule_registry.list_rules()
        }
        unknown_ids = set(modes) - known_rule_ids
        if unknown_ids:
            raise ValueError(
                f"Inspection planner selected unknown rules: {sorted(unknown_ids)}"
            )

        return modes

    def _build_steps(
        self,
        selected_rules: list[Rule],
        selected_modes: dict[str, str],
    ) -> list[InspectionStep]:
        steps = []

        for category in self.CATEGORY_ORDER:
            category_rules = [
                rule for rule in selected_rules
                if rule.category == category
            ]
            if not category_rules:
                continue

            rule_ids = tuple(rule.rule_id for rule in category_rules)
            conditional_ids = tuple(
                rule.rule_id
                for rule in category_rules
                if selected_modes[rule.rule_id] == "CONDITIONAL"
            )

            skill_ids = tuple(
                skill_id
                for skill_id in self.CATEGORY_SKILLS.get(category, ())
                if skill_id in self.available_skills
            )

            steps.append(
                InspectionStep(
                    category=category,
                    rule_ids=rule_ids,
                    conditional_rule_ids=conditional_ids,
                    skill_ids=skill_ids,
                    rationale=self.CATEGORY_RATIONALES[category],
                )
            )

        return steps

    def _collect_skill_ids(
        self,
        steps: list[InspectionStep],
    ) -> tuple[str, ...]:
        skill_ids = []

        for step in steps:
            for skill_id in step.skill_ids:
                if skill_id not in skill_ids:
                    skill_ids.append(skill_id)

        for required_skill in (
            "SKILL_EVIDENCE_REPORTING",
            "SKILL_HUMAN_REVIEW_HANDOFF",
        ):
            if (
                required_skill in self.available_skills
                and required_skill not in skill_ids
            ):
                skill_ids.append(required_skill)

        return tuple(skill_ids)

    def _collect_knowledge_references(
        self,
        context: InspectionContext,
        selected_rules: list[Rule],
    ) -> tuple[KnowledgeReference, ...]:
        selected_categories = {rule.category for rule in selected_rules}
        references = []

        def include(key):
            path, purpose = self.KNOWLEDGE_PATHS[key]
            if path in self.available_paths:
                references.append(
                    KnowledgeReference(path=path, purpose=purpose)
                )

        if "Medical visual" in selected_categories:
            include("medical")

        if "Brand" in selected_categories:
            include("brand")

        if "Localization" in selected_categories:
            include("localization")

        if "Market scope" in selected_categories:
            include("legal_scope")

        include("severity")

        market_path = (
            "knowledge_base/01_Knowledge_Base/market_rules/"
            f"{context.market.upper()}/Market_Scope_Notes.md"
        )
        if (
            "Market scope" in selected_categories
            and market_path in self.available_paths
        ):
            references.append(
                KnowledgeReference(
                    path=market_path,
                    purpose=(
                        "Market-specific scope notes; applicability must "
                        "be assessed against the actual image, purpose and context."
                    ),
                )
            )

        return tuple(references)
