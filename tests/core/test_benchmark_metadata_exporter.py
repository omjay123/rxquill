import json

from rxquill.core.benchmark_metadata_exporter import (
    BenchmarkMetadataExporter,
)
from rxquill.core.benchmark_schemas import BenchmarkQuestionRecord


def make_record(image_id="HV-IMG-001"):
    return BenchmarkQuestionRecord.model_validate({
        "image_id": image_id,
        "question_id": f"{image_id}-PERSON_COUNT",
        "question": "How many people are visible?",
        "ground_truth": 1,
        "answer_source": "scene_spec",
        "evidence_regions": [],
        "validation": {
            "spec_valid": True,
            "render_matches_spec": False,
            "question_answerable": False,
            "answer_verified": False,
        },
        "model_prediction": {},
    })


def make_scene():
    return {
        "scene_id": "HV-SC-001",
        "image_id": "HV-IMG-001",
        "family": "B",
        "objects": [{"name": "adult_person", "count": 1}],
        "relations": [["adult_person", "washing_hands_at", "sink"]],
        "visible_text": [],
        "market": "US",
        "language": "en-US",
        "invariants": ["handwashing action"],
        "defects": [],
        "ground_truth": {
            "person_count": 1,
        },
    }


def test_metadata_preserves_scene_fields_and_links_questions(tmp_path):
    exporter = BenchmarkMetadataExporter(tmp_path)

    metadata = exporter.build_metadata(
        [make_scene()],
        [make_record()],
    )

    image = metadata["images"][0]

    assert metadata["image_count"] == 1
    assert metadata["question_count"] == 1
    assert image["scene_id"] == "HV-SC-001"
    assert image["family"] == "B"
    assert image["market"] == "US"
    assert image["objects"] == [{"name": "adult_person", "count": 1}]
    assert image["ground_truth"] == {"person_count": 1}
    assert image["question_ids"] == ["HV-IMG-001-PERSON_COUNT"]


def test_missing_image_is_not_marked_as_generated(tmp_path):
    exporter = BenchmarkMetadataExporter(tmp_path)

    metadata = exporter.build_metadata(
        [make_scene()],
        [make_record()],
    )

    image = metadata["images"][0]

    assert image["generation_status"] == "NOT_GENERATED"
    assert image["image_path"] is None
    assert image["visual_validation_status"] == "PENDING"


def test_matching_image_file_is_detected_but_not_verified(tmp_path):
    image_dir = tmp_path / "data" / "generated" / "images"
    image_dir.mkdir(parents=True)
    (image_dir / "HV-IMG-001.png").write_bytes(b"test image")

    exporter = BenchmarkMetadataExporter(tmp_path)

    metadata = exporter.build_metadata(
        [make_scene()],
        [make_record()],
    )

    image = metadata["images"][0]

    assert image["generation_status"] == "GENERATED"
    assert image["image_path"] == (
        "data/generated/images/HV-IMG-001.png"
    )
    assert image["visual_validation_status"] == "PENDING"


def test_unrelated_image_is_not_attached(tmp_path):
    image_dir = tmp_path / "data" / "generated" / "images"
    image_dir.mkdir(parents=True)
    (image_dir / "rxquill_1796149161.png").write_bytes(b"test image")

    exporter = BenchmarkMetadataExporter(tmp_path)

    metadata = exporter.build_metadata(
        [make_scene()],
        [make_record()],
    )

    image = metadata["images"][0]

    assert image["generation_status"] == "NOT_GENERATED"
    assert image["image_path"] is None


def test_metadata_json_export_round_trip(tmp_path):
    exporter = BenchmarkMetadataExporter(tmp_path)

    metadata = exporter.build_metadata(
        [make_scene()],
        [make_record()],
    )

    output = tmp_path / "nested" / "metadata.json"
    exporter.export_json(metadata, output)

    loaded = json.loads(output.read_text(encoding="utf-8"))

    assert loaded["dataset_name"] == "HealthVision AI Benchmark"
    assert loaded["image_count"] == 1
    assert loaded["question_count"] == 1
