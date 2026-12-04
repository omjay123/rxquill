import json
from pathlib import Path

import pytest

from rxquill.agents.text_inspection_agent import (
    TextInspectionAgent,
    TextInspectionError,
)
from rxquill.core.data_loader import DataPackLoader
from rxquill.core.rule_registry import RuleRegistry
from rxquill.core.skill_registry import SkillRegistry
from rxquill.core.schemas import FindingStatus


class FakeVLM:
    model = "fake-qwen3-vl"

    def __init__(self, response):
        self.response = response
        self.calls = []

    def analyze(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps(self.response)

    @staticmethod
    def parse_json(content):
        return json.loads(content)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "sample.png"
    path.write_bytes(b"test image")
    return path


@pytest.fixture
def registries():
    loader = DataPackLoader()
    return SkillRegistry(loader), RuleRegistry(loader)


def make_agent(response, registries):
    skills, rules = registries
    vlm = FakeVLM(response)

    agent = TextInspectionAgent(
        vlm_client=vlm,
        skill_registry=skills,
        rule_registry=rules,
    )

    return agent, vlm


def test_text_inspection_returns_structured_finding(image, registries):
    response = {
        "summary": "The visible heading appears correctly spelled.",
        "findings": [
            {
                "rule_id": "HV-TXT-001",
                "status": "PASS",
                "explanation": "The visible heading contains no apparent spelling errors.",
                "evidence": [
                    {
                        "description": "A readable heading appears at the top.",
                        "observed_text": "Your care, clearly explained",
                        "region": None,
                        "confidence": 0.92,
                    }
                ],
                "requires_human_review": False,
            }
        ],
        "uncertainties": [],
    }

    agent, vlm = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=["HV-TXT-001"],
        expected_language="en-US",
    )

    assert len(vlm.calls) == 1
    assert result.agent == "text_inspection"
    assert result.model_name == "fake-qwen3-vl"
    assert result.status == FindingStatus.PASS
    assert len(result.findings) == 1

    finding = result.findings[0]
    assert finding.rule_id == "HV-TXT-001"
    assert finding.status == FindingStatus.PASS
    assert finding.evidence[0].observed_text == "Your care, clearly explained"

    assert result.metadata["expected_language"] == "en-US"


def test_missing_model_finding_becomes_unable_to_verify(image, registries):
    response = {
        "summary": "The text assessment is incomplete.",
        "findings": [],
        "uncertainties": ["The model did not assess the selected rule."],
    }

    agent, _ = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=["HV-TXT-001"],
    )

    assert result.status == FindingStatus.UNABLE_TO_VERIFY
    assert result.findings[0].status == FindingStatus.UNABLE_TO_VERIFY
    assert result.findings[0].requires_human_review is True


def test_no_selected_rules_does_not_call_vlm(image, registries):
    response = {
        "summary": "No checks.",
        "findings": [],
        "uncertainties": [],
    }

    agent, vlm = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=[],
    )

    assert result.status == FindingStatus.NOT_APPLICABLE
    assert result.findings == []
    assert vlm.calls == []


def test_unknown_rule_id_is_rejected(image, registries):
    agent, vlm = make_agent(
        {
            "summary": "No checks.",
            "findings": [],
            "uncertainties": [],
        },
        registries,
    )

    with pytest.raises(TextInspectionError, match="Unknown text rule IDs"):
        agent.run(
            image_path=str(image),
            rule_ids=["HV-UNKNOWN-999"],
        )

    assert vlm.calls == []


def test_model_cannot_return_unselected_rule(image, registries):
    response = {
        "summary": "Unexpected rule.",
        "findings": [
            {
                "rule_id": "HV-TXT-002",
                "status": "PASS",
                "explanation": "No issue observed.",
                "evidence": [],
                "requires_human_review": False,
            }
        ],
        "uncertainties": [],
    }

    agent, _ = make_agent(response, registries)

    with pytest.raises(
        TextInspectionError,
        match="unselected rule IDs",
    ):
        agent.run(
            image_path=str(image),
            rule_ids=["HV-TXT-001"],
        )


def test_missing_image_is_rejected(registries, tmp_path):
    agent, vlm = make_agent(
        {
            "summary": "No checks.",
            "findings": [],
            "uncertainties": [],
        },
        registries,
    )

    with pytest.raises(FileNotFoundError, match="Image not found"):
        agent.run(
            image_path=str(tmp_path / "missing.png"),
            rule_ids=["HV-TXT-001"],
        )

    assert vlm.calls == []
