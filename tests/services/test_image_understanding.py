
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rxquill.services.image_understanding import (
    ImageUnderstandingError,
    ImageUnderstandingService,
)


class FakeVLM:
    model = "qwen3-vl:4b"

    def __init__(self, response):
        self.response = response

    def analyze(self, **kwargs):
        return json.dumps(self.response)

    def parse_json(self, content):
        return json.loads(content)


class FakeSkillRegistry:
    def get(self, skill_id):
        assert skill_id == "SKILL_IMAGE_GROUNDED_QA"
        return SimpleNamespace(
            instructions="Describe only visually supported information."
        )


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "test_image.png"
    path.write_bytes(b"test image content")
    return str(path)


def make_service(response):
    return ImageUnderstandingService(
        vlm_client=FakeVLM(response),
        skill_registry=FakeSkillRegistry(),
    )


def test_question_answering_response(image_file):
    service = make_service({
        "answer": "Two people are visible.",
        "status": "visible",
        "evidence": ["Two distinct people are seated at a table."],
        "uncertainties": [],
        "requires_human_review": False,
    })

    result = service.analyze(
        image_file,
        question="How many people are visible?",
    )

    assert result["analysis"]["answer"] == "Two people are visible."
    assert result["analysis"]["requires_human_review"] is False


def test_unreadable_text_response(image_file):
    service = make_service({
        "status": "not readable",
        "evidence": ["Text is visible on the certificate."],
        "uncertainties": ["Certificate text cannot be read."],
        "requires_human_review": True,
    })

    result = service.analyze(
        image_file,
        question="Can you read the certificate?",
    )

    assert "not readable" in result["analysis"]["answer"].lower()
    assert result["analysis"]["requires_human_review"] is True


def test_image_description_response(image_file):
    service = make_service({
        "scene_description": "A medical office consultation.",
        "people": [
            {
                "visible_description": "Person wearing a white lab coat.",
                "possible_role": "healthcare professional",
                "role_basis": "Lab coat and stethoscope are visible.",
            }
        ],
        "objects": ["table", "stethoscope"],
        "actions": ["gesturing"],
        "environment": "Medical office.",
        "visible_text": ["Partially visible certificate text."],
        "uncertainties": ["Certificate text is not legible."],
        "answer": "A consultation is taking place.",
    })

    result = service.analyze(image_file)

    assert result["analysis"]["scene_description"]
    assert len(result["analysis"]["people"]) == 1


def test_invalid_response_structure(image_file):
    service = make_service({
        "answer": "Two people are visible.",
        "unexpected_field": "invalid",
    })

    with pytest.raises(ImageUnderstandingError):
        service.analyze(
            image_file,
            question="How many people are visible?",
        )


def test_missing_image_is_rejected():
    service = make_service({
        "answer": "Two people are visible.",
        "status": "visible",
    })

    with pytest.raises(ImageUnderstandingError):
        service.analyze("missing_image.png")
