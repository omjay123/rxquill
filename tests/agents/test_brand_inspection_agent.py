import json

import pytest

from rxquill.agents.brand_inspection_agent import (
    BrandInspectionAgent,
    BrandInspectionError,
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
    path = tmp_path / "brand_sample.png"
    path.write_bytes(b"test image")
    return path


@pytest.fixture
def registries():
    loader = DataPackLoader()
    return SkillRegistry(loader), RuleRegistry(loader)


def make_agent(response, registries):
    skills, rules = registries
    vlm = FakeVLM(response)

    agent = BrandInspectionAgent(
        vlm_client=vlm,
        skill_registry=skills,
        rule_registry=rules,
    )

    return agent, vlm


def test_brand_inspection_returns_structured_findings(image, registries):
    response = {
        "summary": "The visible wordmark appears consistent with the guide.",
        "findings": [
            {
                "rule_id": "HV-BRD-001",
                "status": "PASS",
                "explanation": "The visible wordmark reads AURALIS CARE.",
                "evidence": [
                    {
                        "description": "Uppercase wordmark is visible.",
                        "observed_text": "AURALIS CARE",
                        "region": None,
                        "confidence": 0.95,
                    }
                ],
                "requires_human_review": False,
            }
        ],
        "limitations": [
            "The original approved logo asset was not supplied."
        ],
    }

    agent, vlm = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=["HV-BRD-001"],
    )

    assert len(vlm.calls) == 1
    assert result.agent == "brand_inspection"
    assert result.model_name == "fake-qwen3-vl"
    assert result.status == FindingStatus.PASS
    assert len(result.findings) == 1

    finding = result.findings[0]
    assert finding.rule_id == "HV-BRD-001"
    assert finding.status == FindingStatus.PASS
    assert finding.evidence[0].observed_text == "AURALIS CARE"

    assert result.metadata["brand_identity"] == "Auralis Care (synthetic)"
    assert result.metadata["limitations"] == [
        "The original approved logo asset was not supplied."
    ]


def test_missing_model_finding_becomes_unable_to_verify(image, registries):
    response = {
        "summary": "The brand inspection is incomplete.",
        "findings": [],
        "limitations": ["The model could not inspect the wordmark."],
    }

    agent, _ = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=["HV-BRD-001"],
    )

    assert result.status == FindingStatus.UNABLE_TO_VERIFY
    assert result.findings[0].status == FindingStatus.UNABLE_TO_VERIFY
    assert result.findings[0].requires_human_review is True


def test_no_selected_rules_does_not_call_vlm(image, registries):
    agent, vlm = make_agent(
        {
            "summary": "No checks.",
            "findings": [],
            "limitations": [],
        },
        registries,
    )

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
            "limitations": [],
        },
        registries,
    )

    with pytest.raises(
        BrandInspectionError,
        match="Unknown brand rule IDs",
    ):
        agent.run(
            image_path=str(image),
            rule_ids=["HV-BRD-999"],
        )

    assert vlm.calls == []


def test_model_cannot_return_unselected_rule(image, registries):
    response = {
        "summary": "Unexpected rule.",
        "findings": [
            {
                "rule_id": "HV-BRD-002",
                "status": "PASS",
                "explanation": "The palette appears consistent.",
                "evidence": [],
                "requires_human_review": False,
            }
        ],
        "limitations": [],
    }

    agent, _ = make_agent(response, registries)

    with pytest.raises(
        BrandInspectionError,
        match="unselected brand rule IDs",
    ):
        agent.run(
            image_path=str(image),
            rule_ids=["HV-BRD-001"],
        )


def test_missing_image_is_rejected(registries, tmp_path):
    agent, vlm = make_agent(
        {
            "summary": "No checks.",
            "findings": [],
            "limitations": [],
        },
        registries,
    )

    with pytest.raises(FileNotFoundError, match="Image not found"):
        agent.run(
            image_path=str(tmp_path / "missing.png"),
            rule_ids=["HV-BRD-001"],
        )

    assert vlm.calls == []
