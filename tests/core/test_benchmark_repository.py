import json

import pytest

from rxquill.core.benchmark_repository import (
    BenchmarkDatasetRepository,
)


def valid_record(question_id="HV-IMG-TEST-001-Q001"):
    return {
        "image_id": "HV-IMG-TEST-001",
        "question_id": question_id,
        "question": "How many people are visible?",
        "ground_truth": 2,
        "answer_source": "scene_spec",
        "evidence_regions": [],
        "validation": {
            "spec_valid": True,
            "render_matches_spec": True,
            "question_answerable": True,
            "answer_verified": True,
        },
        "model_prediction": {},
    }


def test_missing_dataset_loads_as_empty(tmp_path):
    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark.jsonl"
    )

    assert repository.load() == []
    assert repository.count() == 0


def test_save_and_load_records(tmp_path):
    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark.jsonl"
    )

    saved_count = repository.save([
        valid_record("Q001"),
        valid_record("Q002"),
    ])

    loaded = repository.load()

    assert saved_count == 2
    assert len(loaded) == 2
    assert loaded[0].question_id == "Q001"
    assert loaded[1].ground_truth == 2


def test_saved_file_is_valid_jsonl(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    repository = BenchmarkDatasetRepository(dataset_path=path)

    repository.save([valid_record()])

    lines = path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 1
    assert json.loads(lines[0])["question_id"] == (
        "HV-IMG-TEST-001-Q001"
    )


def test_append_adds_record_without_overwriting(tmp_path):
    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark.jsonl"
    )

    repository.save([valid_record("Q001")])
    count = repository.append(valid_record("Q002"))

    assert count == 2
    assert [r.question_id for r in repository.load()] == [
        "Q001",
        "Q002",
    ]


def test_duplicate_question_id_is_rejected_on_save(tmp_path):
    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark.jsonl"
    )

    with pytest.raises(ValueError, match="Duplicate question_id"):
        repository.save([
            valid_record("Q001"),
            valid_record("Q001"),
        ])


def test_duplicate_question_id_is_rejected_on_append(tmp_path):
    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark.jsonl"
    )

    repository.save([valid_record("Q001")])

    with pytest.raises(ValueError, match="already exists"):
        repository.append(valid_record("Q001"))


def test_invalid_record_is_rejected(tmp_path):
    repository = BenchmarkDatasetRepository(
        dataset_path=tmp_path / "benchmark.jsonl"
    )

    data = valid_record()
    data["answer_source"] = "vlm_generated"

    with pytest.raises(ValueError, match="Invalid benchmark record"):
        repository.save([data])


def test_corrupted_jsonl_is_rejected_on_load(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    path.write_text('{"image_id": "broken"\n', encoding="utf-8")

    repository = BenchmarkDatasetRepository(dataset_path=path)

    with pytest.raises(ValueError, match="Invalid benchmark data"):
        repository.load()


def test_duplicate_ids_in_existing_file_are_rejected(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    repository = BenchmarkDatasetRepository(dataset_path=path)

    payload = valid_record()
    line = json.dumps(payload)
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate question_id"):
        repository.load()
