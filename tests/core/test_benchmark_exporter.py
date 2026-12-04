import csv
import json

from rxquill.core.benchmark_exporter import BenchmarkExporter
from rxquill.core.benchmark_schemas import BenchmarkQuestionRecord


def make_record():
    return BenchmarkQuestionRecord.model_validate({
        "image_id": "HV-IMG-TEST-001",
        "question_id": "HV-IMG-TEST-001-Q001",
        "question": "How many people are visible?",
        "ground_truth": 2,
        "answer_source": "scene_spec",
        "evidence_regions": [
            {
                "x": 0.1,
                "y": 0.2,
                "width": 0.3,
                "height": 0.4,
            }
        ],
        "validation": {
            "spec_valid": True,
            "render_matches_spec": False,
            "question_answerable": False,
            "answer_verified": False,
        },
        "model_prediction": {},
    })


def test_export_csv_creates_file_and_header(tmp_path):
    output = tmp_path / "nested" / "benchmark.csv"

    count = BenchmarkExporter().export_csv(
        [make_record()],
        output,
    )

    assert count == 1
    assert output.exists()

    with output.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert "question_id" in reader.fieldnames
        assert "ground_truth" in reader.fieldnames
        assert "answer_verified" in reader.fieldnames


def test_export_preserves_reference_answer_and_validation(tmp_path):
    output = tmp_path / "benchmark.csv"

    BenchmarkExporter().export_csv([make_record()], output)

    with output.open(encoding="utf-8-sig", newline="") as file:
        row = next(csv.DictReader(file))

    assert row["ground_truth"] == "2"
    assert row["ground_truth_type"] == "int"
    assert row["answer_source"] == "scene_spec"
    assert row["spec_valid"] == "True"
    assert row["render_matches_spec"] == "False"
    assert row["answer_verified"] == "False"
    assert row["validation_status"] == "PENDING_VISUAL_VALIDATION"


def test_export_preserves_evidence_regions_as_json(tmp_path):
    output = tmp_path / "benchmark.csv"

    BenchmarkExporter().export_csv([make_record()], output)

    with output.open(encoding="utf-8-sig", newline="") as file:
        row = next(csv.DictReader(file))

    evidence = json.loads(row["evidence_regions"])

    assert len(evidence) == 1
    assert evidence[0]["x"] == 0.1


def test_empty_export_creates_header_only_csv(tmp_path):
    output = tmp_path / "empty.csv"

    count = BenchmarkExporter().export_csv([], output)

    assert count == 0

    with output.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == BenchmarkExporter.CSV_FIELDS
        assert list(reader) == []
