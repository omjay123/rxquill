import pytest
from pydantic import ValidationError

from rxquill.core.benchmark_schemas import (
    BenchmarkQuestionRecord,
)


def valid_record():
    return {
        "image_id": "HV-IMG-TEST-001",
        "question_id": "HV-IMG-TEST-001-Q001",
        "question": "How many people are visible?",
        "ground_truth": 2,
        "answer_source": "scene_spec",
        "evidence_regions": [
            {
                "x": 0.1,
                "y": 0.2,
                "width": 0.4,
                "height": 0.5,
                "coordinate_system": "normalized_0_to_1",
            }
        ],
        "validation": {
            "spec_valid": True,
            "render_matches_spec": True,
            "question_answerable": True,
            "answer_verified": True,
        },
        "model_prediction": {},
    }


def test_valid_benchmark_record():
    record = BenchmarkQuestionRecord.model_validate(valid_record())

    assert record.image_id == "HV-IMG-TEST-001"
    assert record.ground_truth == 2
    assert record.validation.answer_verified is True


def test_unverified_record_is_allowed():
    data = valid_record()
    data["validation"]["answer_verified"] = False

    record = BenchmarkQuestionRecord.model_validate(data)

    assert record.validation.answer_verified is False


def test_cannot_verify_answer_when_render_does_not_match():
    data = valid_record()
    data["validation"]["render_matches_spec"] = False

    with pytest.raises(ValidationError):
        BenchmarkQuestionRecord.model_validate(data)


def test_evidence_region_cannot_extend_beyond_image():
    data = valid_record()
    data["evidence_regions"][0]["x"] = 0.8

    with pytest.raises(ValidationError):
        BenchmarkQuestionRecord.model_validate(data)


def test_invalid_answer_source_is_rejected():
    data = valid_record()
    data["answer_source"] = "vlm_generated"

    with pytest.raises(ValidationError):
        BenchmarkQuestionRecord.model_validate(data)


def test_unknown_fields_are_rejected():
    data = valid_record()
    data["unapproved_field"] = "unexpected"

    with pytest.raises(ValidationError):
        BenchmarkQuestionRecord.model_validate(data)
