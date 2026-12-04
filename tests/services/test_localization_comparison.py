import json

import pytest

from rxquill.services.localization_comparison import (
    LocalizationComparisonError,
    LocalizationComparisonService,
)


class FakeVLM:
    model = "fake-vlm"

    def __init__(self, response):
        self.response = response
        self.received_paths = None
        self.received_prompt = None

    def analyze_images(self, image_paths, **kwargs):
        self.received_paths = image_paths
        self.received_prompt = kwargs["user_prompt"]
        return json.dumps(self.response)

    @staticmethod
    def parse_json(content):
        return json.loads(content)


def valid_response():
    return {
        "status": "NEEDS_HUMAN_REVIEW",
        "summary": "The candidate requires bilingual and visual review.",
        "translation_assessment": "Visible wording appears consistent.",
        "invariant_assessment": "The main objects appear preserved.",
        "findings": [],
        "evidence": ["The candidate contains visible localized text."],
        "limitations": ["Semantic equivalence cannot be established automatically."],
    }


def test_comparison_passes_both_images_to_vlm(tmp_path):
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    source.write_bytes(b"source")
    target.write_bytes(b"target")

    vlm = FakeVLM(valid_response())
    service = LocalizationComparisonService(vlm)

    result = service.compare(
        source,
        target,
        target_market="DE",
        target_language="de-DE",
        source_copy="Your care, clearly explained",
        target_copy="Ihre Versorgung – klar erklärt",
        locked_invariants=["consultation", "meaning", "qualifiers"],
    )

    assert vlm.received_paths == [source.resolve(), target.resolve()]
    assert "IMAGE 1 (original)" in vlm.received_prompt
    assert "IMAGE 2 (localized candidate)" in vlm.received_prompt
    assert result["target_market"] == "DE"
    assert result["target_language"] == "de-DE"
    assert result["requires_human_review"] is True


def test_model_cannot_disable_human_review(tmp_path):
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    source.write_bytes(b"source")
    target.write_bytes(b"target")

    response = valid_response()
    response["requires_human_review"] = False

    service = LocalizationComparisonService(FakeVLM(response))
    result = service.compare(source, target, "IN", "hi-IN")

    assert result["requires_human_review"] is True


def test_missing_source_image_is_rejected(tmp_path):
    target = tmp_path / "target.png"
    target.write_bytes(b"target")

    service = LocalizationComparisonService(FakeVLM(valid_response()))

    with pytest.raises(FileNotFoundError, match="Source image not found"):
        service.compare(tmp_path / "missing.png", target, "DE", "de-DE")


def test_missing_target_image_is_rejected(tmp_path):
    source = tmp_path / "source.png"
    source.write_bytes(b"source")

    service = LocalizationComparisonService(FakeVLM(valid_response()))

    with pytest.raises(FileNotFoundError, match="Target image not found"):
        service.compare(source, tmp_path / "missing.png", "DE", "de-DE")


def test_invalid_vlm_rule_id_is_rejected(tmp_path):
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    source.write_bytes(b"source")
    target.write_bytes(b"target")

    response = valid_response()
    response["findings"] = [{
        "rule_id": "UNKNOWN-RULE",
        "severity": "Critical",
        "status": "POTENTIAL_ISSUE",
        "title": "Unexpected issue",
        "explanation": "Test",
        "evidence": [],
        "recommended_action": "Review",
    }]

    service = LocalizationComparisonService(FakeVLM(response))

    with pytest.raises(LocalizationComparisonError, match="Invalid localization"):
        service.compare(source, target, "DE", "de-DE")


def test_missing_market_is_rejected(tmp_path):
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    source.write_bytes(b"source")
    target.write_bytes(b"target")

    service = LocalizationComparisonService(FakeVLM(valid_response()))

    with pytest.raises(ValueError, match="Target market is required"):
        service.compare(source, target, "", "de-DE")
