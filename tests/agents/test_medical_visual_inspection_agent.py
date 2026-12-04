import json

import pytest

from rxquill.agents.medical_visual_inspection_agent import (
    MedicalVisualInspectionAgent,
    MedicalVisualInspectionError,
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
    path = tmp_path / "medical_sample.png"
    path.write_bytes(b"test image")
    return path


@pytest.fixture
def registries():
    loader = DataPackLoader()
    return SkillRegistry(loader), RuleRegistry(loader)


def make_agent(response, registries):
    skills, rules = registries
    vlm = FakeVLM(response)

    agent = MedicalVisualInspectionAgent(
        vlm_client=vlm,
        skill_registry=skills,
        rule_registry=rules,
    )

    return agent, vlm


def test_medical_inspection_returns_structured_finding(image, registries):
    response = {
        "summary": "The visible stethoscope components appear consistent with the reference.",
        "findings": [
            {
                "rule_id": "HV-MED-001",
                "status": "PASS",
                "explanation": "The earpieces, tubing and chestpiece are visible.",
                "evidence": [
                    {
                        "description": "A chestpiece is visible near the lower end of the tubing.",
                        "observed_text": None,
                        "region": None,
                        "confidence": 0.91,
                    }
                ],
                "requires_human_review": False,
            }
        ],
        "limitations": [],
        "requires_human_review": False,
    }

    agent, vlm = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=["HV-MED-001"],
    )

    assert len(vlm.calls) == 1
    assert result.agent == "medical_visual_inspection"
    assert result.model_name == "fake-qwen3-vl"
    assert result.status == FindingStatus.PASS
    assert len(result.findings) == 1
    assert result.findings[0].rule_id == "HV-MED-001"
    assert result.findings[0].status == FindingStatus.PASS
    assert result.metadata["reference_type"] == "Synthetic benchmark specifications"


def test_missing_model_finding_becomes_unable_to_verify(image, registries):
    response = {
        "summary": "The assessment is incomplete.",
        "findings": [],
        "limitations": ["The relevant region is cropped."],
        "requires_human_review": True,
    }

    agent, _ = make_agent(response, registries)

    result = agent.run(
        image_path=str(image),
        rule_ids=["HV-MED-001"],
    )

    assert result.status == FindingStatus.UNABLE_TO_VERIFY
    assert result.findings[0].status == FindingStatus.UNABLE_TO_VERIFY
    assert result.findings[0].requires_human_review is True
    assert result.metadata["requires_human_review"] is True


def test_no_selected_rules_does_not_call_vlm(image, registries):
    agent, vlm = make_agent(
        {
            "summary": "No checks.",
            "findings": [],
            "limitations": [],
            "requires_human_review": False,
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
            "requires_human_review": False,
        },
        registries,
    )

    with pytest.raises(
        MedicalVisualInspectionError,
        match="Unknown medical rule IDs",
    ):
        agent.run(
            image_path=str(image),
            rule_ids=["HV-MED-999"],
        )

    assert vlm.calls == []


def test_model_cannot_return_unselected_rule(image, registries):
    response = {
        "summary": "Unexpected rule.",
        "findings": [
            {
                "rule_id": "HV-MED-002",
                "status": "PASS",
                "explanation": "Anatomy appears consistent.",
                "evidence": [],
                "requires_human_review": False,
            }
        ],
        "limitations": [],
        "requires_human_review": False,
    }

    agent, _ = make_agent(response, registries)

    with pytest.raises(
        MedicalVisualInspectionError,
        match="unselected medical rule IDs",
    ):
        agent.run(
            image_path=str(image),
            rule_ids=["HV-MED-001"],
        )


def test_missing_image_is_rejected(registries, tmp_path):
    agent, vlm = make_agent(
        {
            "summary": "No checks.",
            "findings": [],
            "limitations": [],
            "requires_human_review": False,
        },
        registries,
    )

    with pytest.raises(FileNotFoundError, match="Image not found"):
        agent.run(
            image_path=str(tmp_path / "missing.png"),
            rule_ids=["HV-MED-001"],
        )

    assert vlm.calls == []
