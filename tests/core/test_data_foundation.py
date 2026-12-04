from pathlib import Path

import pytest

from rxquill.core.data_loader import DataPackLoader
from rxquill.core.market_selector import MarketSelector
from rxquill.core.rule_registry import RuleRegistry
from rxquill.core.schemas import (
    Evidence,
    EvidenceRegion,
    Finding,
    FindingStatus,
    Severity,
)
from rxquill.core.skill_registry import SkillRegistry


@pytest.fixture
def loader():
    return DataPackLoader(Path.cwd())


def test_application_config_loads(loader):
    config = loader.load_application_config()

    assert "US" in config["markets"]["markets"]
    assert "DE" in config["markets"]["markets"]
    assert "IN" in config["markets"]["markets"]
    assert config["brand"]["fictional"] is True


def test_scene_specs_load(loader):
    scenes = loader.load_scene_specs()

    assert len(scenes) >= 1
    assert all("scene_id" in scene for scene in scenes)


def test_all_agent_skills_load(loader):
    registry = SkillRegistry(loader)

    assert len(registry) == 11
    assert registry.get("SKILL_IMAGE_GENERATION").instructions
    assert registry.search("localization")


def test_rule_registry_loads_real_rule_ids(loader):
    registry = RuleRegistry(loader)

    assert len(registry.rules) > 0
    assert registry.get("HV-TXT-001").category == "Text"
    assert registry.references_for_market("DE")


def test_market_selector_supports_three_markets(loader):
    config = loader.load_application_config()
    rules = RuleRegistry(loader)
    selector = MarketSelector(config["markets"], config["rules"], rules)

    us = selector.select("US")
    germany = selector.select("DE", "de-DE")
    india = selector.select("IN", "hi-IN")

    assert us.language == "en-US"
    assert germany.language == "de-DE"
    assert india.language == "hi-IN"
    assert len(us.generic_rules) == len(rules.rules)


def test_market_selector_rejects_invalid_language(loader):
    config = loader.load_application_config()
    rules = RuleRegistry(loader)
    selector = MarketSelector(config["markets"], config["rules"], rules)

    with pytest.raises(ValueError):
        selector.select("DE", "hi-IN")


def test_finding_schema_validates_evidence():
    finding = Finding(
        rule_id="HV-TXT-006",
        title="Text overlap",
        severity=Severity.WARNING,
        status=FindingStatus.POTENTIAL_ISSUE,
        explanation="Visible text may overlap another visual element.",
        evidence=[
            Evidence(
                description="Text region near the lower edge",
                region=EvidenceRegion(
                    x=0.2, y=0.3, width=0.2, height=0.1
                ),
                confidence=0.91,
            )
        ],
    )

    assert finding.status == FindingStatus.POTENTIAL_ISSUE
    assert finding.evidence[0].confidence == 0.91
