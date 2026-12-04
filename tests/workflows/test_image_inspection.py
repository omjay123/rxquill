from pathlib import Path

import pytest

from rxquill.agents.image_understanding_agent import ImageUnderstandingAgent
from rxquill.core.inspection_plan import (
    InspectionContext,
    InspectionPlan,
)
from rxquill.core.schemas import (
    CheckResult,
    Finding,
    FindingStatus,
    Severity,
)
from rxquill.workflows.image_inspection import ImageInspectionWorkflow


def make_plan(context, rule_ids):
    default_languages = {
        "US": "en-US",
        "DE": "de-DE",
        "IN": "en-IN",
    }

    return InspectionPlan(
        market=context.market,
        language=context.language or default_languages[context.market],
        image_family=context.image_family,
        steps=(),
        selected_rule_ids=tuple(rule_ids),
        conditional_rule_ids=(),
        skills=(),
        knowledge_references=(),
        regulatory_references=(),
        human_review_required=("Human review is required.",),
    )


def make_check_result(agent, rule_ids, **metadata):
    findings = [
        Finding(
            rule_id=rule_id,
            title=f"Test finding for {rule_id}",
            severity=Severity.ADVISORY,
            status=FindingStatus.PASS,
            explanation="The test inspection completed successfully.",
        )
        for rule_id in rule_ids
    ]

    return CheckResult(
        check_id=f"TEST-{agent.upper()}",
        agent=agent,
        status=FindingStatus.PASS,
        summary="Test inspection completed.",
        findings=findings,
        metadata={"checked_rule_ids": list(rule_ids), **metadata},
    )




class FakePlanBuilder:
    def __init__(self):
        self.received_context = None

    def build(self, context):
        self.received_context = context
        return make_plan(
            context,
            ["HV-VIS-001", "HV-REV-001"],
        )


class FakeImageUnderstandingService:
    def __init__(self):
        self.received_path = None

    def analyze(self, image_path):
        self.received_path = image_path
        return {
            "image_path": image_path,
            "model": "fake-vlm",
            "analysis": {
                "scene_description": "A healthcare consultation room",
                "people": [],
                "objects": ["chair", "table"],
                "actions": [],
                "environment": "Healthcare room",
                "visible_text": [],
                "uncertainties": [],
                "answer": "A healthcare consultation room is visible.",
            },
        }


@pytest.fixture
def workflow():
    plan_builder = FakePlanBuilder()
    service = FakeImageUnderstandingService()
    agent = ImageUnderstandingAgent(service=service)

    instance = ImageInspectionWorkflow(
        plan_builder=plan_builder,
        image_understanding_agent=agent,
    )

    return instance, plan_builder, service


def test_workflow_builds_plan_and_understands_image(
    workflow,
    tmp_path,
):
    instance, plan_builder, service = workflow

    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    context = InspectionContext(
        market="US",
        visible_text=False,
    )

    result = instance.run(
        image_path=str(image),
        context=context,
    )

    assert plan_builder.received_context == context
    assert service.received_path == str(image.resolve())

    assert result["plan"].selected_rule_ids == (
        "HV-VIS-001",
        "HV-REV-001",
    )

    assert result["image_understanding"]["agent"] == "image_understanding"
    assert result["image_understanding"]["model"] == "fake-vlm"
    assert (
        result["image_understanding"]["analysis"]["scene_description"]
        == "A healthcare consultation room"
    )


def test_workflow_rejects_missing_image(workflow, tmp_path):
    instance, plan_builder, service = workflow

    missing_image = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError, match="Image not found"):
        instance.run(
            image_path=str(missing_image),
            context=InspectionContext(market="US"),
        )

    assert plan_builder.received_context is None
    assert service.received_path is None


def test_agent_wraps_existing_understanding_service(tmp_path):
    service = FakeImageUnderstandingService()
    agent = ImageUnderstandingAgent(service=service)

    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    result = agent.run(str(image))

    assert result["agent"] == "image_understanding"
    assert result["model"] == "fake-vlm"
    assert result["image_path"] == str(image)
    assert "scene_description" in result["analysis"]

class TextEnabledPlanBuilder:
    def build(self, context):
        return make_plan(
            context,
            [
                "HV-VIS-001",
                "HV-TXT-001",
                "HV-TXT-003",
                "HV-REV-001",
            ],
        )

class FakeTextInspectionAgent:
    def __init__(self):
        self.received_arguments = None

    def run(self, **kwargs):
        self.received_arguments = kwargs
        return make_check_result(
            "text_inspection",
            kwargs["rule_ids"],
            expected_language=kwargs["expected_language"],
        )


def test_workflow_runs_text_agent_for_selected_text_rules(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    understanding_service = FakeImageUnderstandingService()
    understanding_agent = ImageUnderstandingAgent(
        service=understanding_service
    )
    text_agent = FakeTextInspectionAgent()

    workflow = ImageInspectionWorkflow(
        plan_builder=TextEnabledPlanBuilder(),
        image_understanding_agent=understanding_agent,
        text_inspection_agent=text_agent,
    )

    context = InspectionContext(
        market="DE",
        language="de-DE",
        visible_text=True,
    )

    result = workflow.run(
        image_path=str(image),
        context=context,
    )

    assert text_agent.received_arguments == {
        "image_path": str(image.resolve()),
        "rule_ids": ["HV-TXT-001", "HV-TXT-003"],
        "expected_language": "de-DE",
    }

    assert result["text_inspection"].agent == "text_inspection"
    assert result["text_inspection"].metadata["expected_language"] == "de-DE"


def test_workflow_skips_text_agent_when_no_text_rules_selected(
    workflow,
    tmp_path,
):
    instance, _, _ = workflow

    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    result = instance.run(
        image_path=str(image),
        context=InspectionContext(
            market="US",
            visible_text=False,
        ),
    )

    assert result["text_inspection"] is None


def test_workflow_requires_text_agent_when_text_rules_selected(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    understanding_agent = ImageUnderstandingAgent(
        service=FakeImageUnderstandingService()
    )

    workflow = ImageInspectionWorkflow(
        plan_builder=TextEnabledPlanBuilder(),
        image_understanding_agent=understanding_agent,
    )

    with pytest.raises(
        RuntimeError,
        match="no TextInspectionAgent",
    ):
        workflow.run(
            image_path=str(image),
            context=InspectionContext(
                market="DE",
                language="de-DE",
                visible_text=True,
            ),
        )


class BrandEnabledPlanBuilder:
    def build(self, context):
        return make_plan(
            context,
            [
                "HV-VIS-001",
                "HV-BRD-001",
                "HV-BRD-002",
                "HV-REV-001",
            ],
        )

class FakeBrandInspectionAgent:
    def __init__(self):
        self.received_arguments = None

    def run(self, **kwargs):
        self.received_arguments = kwargs
        return make_check_result("brand_inspection", kwargs["rule_ids"])


def test_workflow_runs_brand_agent_for_selected_brand_rules(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    understanding_agent = ImageUnderstandingAgent(
        service=FakeImageUnderstandingService()
    )
    brand_agent = FakeBrandInspectionAgent()

    workflow = ImageInspectionWorkflow(
        plan_builder=BrandEnabledPlanBuilder(),
        image_understanding_agent=understanding_agent,
        brand_inspection_agent=brand_agent,
    )

    result = workflow.run(
        image_path=str(image),
        context=InspectionContext(
            market="US",
            brand_guided=True,
        ),
    )

    assert brand_agent.received_arguments == {
        "image_path": str(image.resolve()),
        "rule_ids": ["HV-BRD-001", "HV-BRD-002"],
    }

    assert result["brand_inspection"].agent == "brand_inspection"


def test_workflow_skips_brand_agent_when_no_brand_rules_selected(
    workflow,
    tmp_path,
):
    instance, _, _ = workflow

    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    result = instance.run(
        image_path=str(image),
        context=InspectionContext(
            market="US",
            brand_guided=False,
        ),
    )

    assert result["brand_inspection"] is None


def test_workflow_requires_brand_agent_when_brand_rules_selected(
    tmp_path,
):
    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    understanding_agent = ImageUnderstandingAgent(
        service=FakeImageUnderstandingService()
    )

    workflow = ImageInspectionWorkflow(
        plan_builder=BrandEnabledPlanBuilder(),
        image_understanding_agent=understanding_agent,
    )

    with pytest.raises(
        RuntimeError,
        match="no BrandInspectionAgent",
    ):
        workflow.run(
            image_path=str(image),
            context=InspectionContext(
                market="US",
                brand_guided=True,
            ),
        )


class MedicalEnabledPlanBuilder:
    def build(self, context):
        return make_plan(
            context,
            [
                "HV-VIS-001",
                "HV-MED-001",
                "HV-MED-003",
                "HV-REV-001",
            ],
        )


class FakeMedicalVisualInspectionAgent:
    def __init__(self):
        self.received_arguments = None

    def run(self, **kwargs):
        self.received_arguments = kwargs
        return make_check_result("medical_visual_inspection", kwargs["rule_ids"])


def test_workflow_runs_medical_agent_for_selected_rules(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    understanding_agent = ImageUnderstandingAgent(
        service=FakeImageUnderstandingService()
    )
    medical_agent = FakeMedicalVisualInspectionAgent()

    workflow = ImageInspectionWorkflow(
        plan_builder=MedicalEnabledPlanBuilder(),
        image_understanding_agent=understanding_agent,
        medical_visual_inspection_agent=medical_agent,
    )

    result = workflow.run(
        image_path=str(image),
        context=InspectionContext(
            market="IN",
            clinical_scene=True,
            reference_constrained=True,
        ),
    )

    assert medical_agent.received_arguments == {
        "image_path": str(image.resolve()),
        "rule_ids": ["HV-MED-001", "HV-MED-003"],
    }
    assert result["medical_visual_inspection"].agent == (
        "medical_visual_inspection"
    )


def test_workflow_skips_medical_agent_when_no_medical_rules_selected(
    workflow,
    tmp_path,
):
    instance, _, _ = workflow

    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    result = instance.run(
        image_path=str(image),
        context=InspectionContext(
            market="US",
            clinical_scene=False,
        ),
    )

    assert result["medical_visual_inspection"] is None


def test_workflow_requires_medical_agent_when_rules_selected(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(b"test image")

    understanding_agent = ImageUnderstandingAgent(
        service=FakeImageUnderstandingService()
    )

    workflow = ImageInspectionWorkflow(
        plan_builder=MedicalEnabledPlanBuilder(),
        image_understanding_agent=understanding_agent,
    )

    with pytest.raises(
        RuntimeError,
        match="no MedicalVisualInspectionAgent",
    ):
        workflow.run(
            image_path=str(image),
            context=InspectionContext(
                market="IN",
                clinical_scene=True,
            ),
        )
