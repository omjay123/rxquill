"""Build the draft HealthVision benchmark question dataset."""

from collections import Counter
from pathlib import Path

from rxquill.core.benchmark_question_factory import BenchmarkQuestionFactory
from rxquill.core.benchmark_repository import BenchmarkDatasetRepository
from rxquill.core.data_loader import DataPackLoader


def main():
    project_root = Path(__file__).resolve().parents[1]

    loader = DataPackLoader(project_root)
    scene_specs = loader.load_scene_specs()

    factory = BenchmarkQuestionFactory()
    records = factory.build_from_scene_specs(scene_specs)

    repository = BenchmarkDatasetRepository(project_root=project_root)
    saved_count = repository.save(records)

    loaded_records = repository.load()
    image_counts = Counter(record.image_id for record in loaded_records)

    print("\n===== BENCHMARK DATASET BUILD =====")
    print(f"Scene specifications loaded: {len(scene_specs)}")
    print(f"Question records generated: {len(records)}")
    print(f"Question records saved: {saved_count}")
    print(f"Question records reloaded: {len(loaded_records)}")
    print(f"Unique images represented: {len(image_counts)}")
    print(f"Dataset path: {repository.dataset_path}")

    print("\n===== QUESTIONS PER IMAGE =====")
    for image_id, count in sorted(image_counts.items()):
        print(f"{image_id}: {count}")

    verified = sum(
        record.validation.answer_verified for record in loaded_records
    )
    pending = len(loaded_records) - verified

    print("\n===== VALIDATION STATUS =====")
    print(f"Verified answers: {verified}")
    print(f"Pending visual verification: {pending}")
    print("Dataset status: DRAFT — NOT VISUALLY VALIDATED")


if __name__ == "__main__":
    main()
