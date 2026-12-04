import json
from pathlib import Path

import pytest

from rxquill.core.benchmark_question_factory import (
    BenchmarkQuestionFactory,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_scene_specs():
    path = (
        PROJECT_ROOT
        / "data"
        / "healthvision_v1_2"
        / "generation_specs"
        / "04_Image_Generation_Data"
        / "scene_specs.jsonl"
    )

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_factory_generates_24_questions_from_six_scenes():
    factory = BenchmarkQuestionFactory()

    records = factory.build_from_scene_specs(load_scene_specs())

    assert len(records) == 24
    assert len({record.question_id for record in records}) == 24
    assert len({record.image_id for record in records}) == 6


def test_every_answer_is_derived_from_scene_spec():
    scenes = load_scene_specs()
    records = BenchmarkQuestionFactory().build_from_scene_specs(scenes)

    expected = {
        (scene["image_id"], field): answer
        for scene in scenes
        for field, answer in scene["ground_truth"].items()
    }

    for record in records:
        assert record.ground_truth == expected[
            (record.image_id, record.question_id[len(record.image_id) + 1:].lower())
        ]


def test_generated_records_are_not_marked_visually_verified():
    records = BenchmarkQuestionFactory().build_from_scene_specs(
        load_scene_specs()
    )

    for record in records:
        assert record.answer_source == "scene_spec"
        assert record.validation.spec_valid is True
        assert record.validation.render_matches_spec is False
        assert record.validation.question_answerable is False
        assert record.validation.answer_verified is False


def test_unknown_ground_truth_field_is_rejected():
    scene = {
        "scene_id": "HV-SC-TEST",
        "image_id": "HV-IMG-TEST",
        "ground_truth": {
            "unknown_field": "unknown",
        },
    }

    with pytest.raises(ValueError, match="No question template"):
        BenchmarkQuestionFactory().build_from_scene_specs([scene])


def test_duplicate_image_id_is_rejected():
    scene = {
        "scene_id": "HV-SC-TEST",
        "image_id": "HV-IMG-TEST",
        "ground_truth": {"person_count": 1},
    }

    with pytest.raises(ValueError, match="Duplicate image_id"):
        BenchmarkQuestionFactory().build_from_scene_specs([
            scene,
            scene,
        ])


def test_missing_ground_truth_is_rejected():
    scene = {
        "scene_id": "HV-SC-TEST",
        "image_id": "HV-IMG-TEST",
        "ground_truth": {},
    }

    with pytest.raises(ValueError, match="no usable ground_truth"):
        BenchmarkQuestionFactory().build_from_scene_specs([scene])


def test_factory_records_can_be_persisted_and_reloaded(tmp_path):
    from rxquill.core.benchmark_repository import (
        BenchmarkDatasetRepository,
    )

    scenes = load_scene_specs()
    records = BenchmarkQuestionFactory().build_from_scene_specs(scenes)

    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark_questions.jsonl"
    )

    saved_count = repository.save(records)
    loaded = repository.load()

    assert saved_count == 24
    assert len(loaded) == 24
    assert loaded[0].question_id == records[0].question_id
    assert all(not record.validation.answer_verified for record in loaded)
