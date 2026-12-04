import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rxquill.core.data_loader import DataPackLoader
from rxquill.core.inspection_plan import (
    InspectionContext,
    InspectionPlanBuilder,
)
from rxquill.core.market_selector import MarketSelector
from rxquill.core.rule_registry import RuleRegistry
from rxquill.core.skill_registry import SkillRegistry


@pytest.fixture
def builder():
    loader = DataPackLoader()
    rules = RuleRegistry(loader)
    skills = SkillRegistry(loader)

    market_config = loader.load_yaml(
        "knowledge_base/config/09_Config/market_config.yaml"
    )
    rule_config = loader.load_yaml(
        "knowledge_base/config/09_Config/rule_engine_config.yaml"
    )

    selector = MarketSelector(
        market_config,
        rule_config,
        rules,
    )

    return InspectionPlanBuilder(
        loader,
        rules,
        skills,
        selector,
    )


def test_default_plan_includes_visual_text_and_human_review(builder):
    plan = builder.build(
        InspectionContext(market="US")
    )

    assert plan.market == "US"
    assert "HV-VIS-001" in plan.selected_rule_ids
    assert "HV-TXT-001" in plan.selected_rule_ids
    assert "HV-REV-001" in plan.selected_rule_ids

    assert "HV-TXT-001" in plan.conditional_rule_ids
    assert "HV-REG-001" in plan.conditional_rule_ids

    assert "HV-BRD-001" not in plan.selected_rule_ids
    assert "HV-MED-001" not in plan.selected_rule_ids


def test_brand_localization_and_medical_checks(builder):
    context = InspectionContext(
        market="DE",
        language="de-DE",
        visible_text=True,
        localized=True,
        brand_guided=True,
        clinical_scene=True,
        reference_constrained=True,
        reference_available=True,
        anatomy_present=True,
    )

    plan = builder.build(context)

    assert plan.market == "DE"
    assert plan.language == "de-DE"

    assert "HV-BRD-001" in plan.selected_rule_ids
    assert "HV-LOC-001" in plan.selected_rule_ids
    assert "HV-MED-001" in plan.selected_rule_ids
    assert "HV-MED-002" in plan.selected_rule_ids
    assert "HV-MED-003" in plan.selected_rule_ids

    assert "HV-MED-004" not in plan.selected_rule_ids

    skill_ids = {skill.skill_id for skill in plan.skills}
    assert "SKILL_BRAND_REVIEW" in skill_ids
    assert "SKILL_LOCALIZATION" in skill_ids
    assert "SKILL_MEDICAL_VISUAL_VERIFICATION" in skill_ids

    knowledge_paths = {
        reference.path for reference in plan.knowledge_references
    }
    assert any("Auralis_Care_Brand_Guide.md" in path for path in knowledge_paths)
    assert any("Context_Aware_Localization_Guide.md" in path for path in knowledge_paths)
    assert any("Synthetic_Visual_Reference_Cards.md" in path for path in knowledge_paths)


def test_market_scope_rules_remain_conditional(builder):
    context = InspectionContext(
        market="IN",
        language="hi-IN",
        health_claim=True,
        product_category_known=False,
        device_category_known=False,
        purpose_known=True,
        audience_known=True,
        channel_known=True,
    )

    plan = builder.build(context)

    assert plan.market == "IN"
    assert "HV-REG-001" in plan.selected_rule_ids
    assert "HV-REG-002" in plan.selected_rule_ids

    assert "HV-REG-001" in plan.conditional_rule_ids
    assert "HV-REG-002" in plan.conditional_rule_ids

    assert plan.regulatory_references
    assert all(
        reference.market == "IN"
        for reference in plan.regulatory_references
    )


def test_complete_scope_does_not_select_scope_unclear_rule(builder):
    context = InspectionContext(
        market="US",
        product_category_known=True,
        device_category_known=True,
        purpose_known=True,
        audience_known=True,
        channel_known=True,
    )

    plan = builder.build(context)

    assert "HV-REG-001" not in plan.selected_rule_ids


def test_non_text_image_does_not_select_text_rules(builder):
    plan = builder.build(
        InspectionContext(
            market="US",
            visible_text=False,
        )
    )

    assert not any(
        rule_id.startswith("HV-TXT-")
        for rule_id in plan.selected_rule_ids
    )


def test_uploaded_image_selects_privacy_check(builder):
    plan = builder.build(
        InspectionContext(
            market="IN",
            uploaded_or_external=True,
        )
    )

    assert "HV-PRV-001" in plan.selected_rule_ids
    assert "HV-PRV-001" in plan.conditional_rule_ids


def test_every_selected_rule_exists_in_registry(builder):
    plan = builder.build(
        InspectionContext(
            market="DE",
            language="de-DE",
            visible_text=True,
            localized=True,
            brand_guided=True,
            clinical_scene=True,
            reference_constrained=True,
            reference_available=True,
            anatomy_present=True,
            promotional_content=True,
            before_after=True,
            approved_message_present=True,
            health_claim=True,
            infographic=True,
            essential_text=True,
            uploaded_or_external=True,
        )
    )

    known_ids = {
        rule.rule_id
        for rule in builder.rule_registry.list_rules()
    }

    assert set(plan.selected_rule_ids).issubset(known_ids)
    assert plan.steps
    assert plan.skills
    assert plan.knowledge_references
