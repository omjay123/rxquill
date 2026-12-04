"""Export image-family metadata for the HealthVision benchmark."""

from pathlib import Path

from rxquill.core.benchmark_metadata_exporter import (
    BenchmarkMetadataExporter,
)
from rxquill.core.benchmark_repository import BenchmarkDatasetRepository
from rxquill.core.data_loader import DataPackLoader


def main():
    project_root = Path(__file__).resolve().parents[1]

    loader = DataPackLoader(project_root)
    scene_specs = loader.load_scene_specs()

    repository = BenchmarkDatasetRepository(project_root=project_root)
    records = repository.load()

    exporter = BenchmarkMetadataExporter(project_root)

    metadata = exporter.build_metadata(scene_specs, records)

    output_path = (
        project_root
        / "data"
        / "generated"
        / "benchmark"
        / "benchmark_metadata.json"
    )

    exporter.export_json(metadata, output_path)

    print("\n===== BENCHMARK METADATA EXPORT =====")
    print(f"Images represented: {metadata['image_count']}")
    print(f"Questions linked: {metadata['question_count']}")
    print(
        "Visually validated images: "
        f"{metadata['visually_validated_image_count']}"
    )
    print(f"Metadata path: {output_path}")

    print("\n===== IMAGE STATUS =====")
    for image in metadata["images"]:
        print(
            f"{image['image_id']}: "
            f"{image['generation_status']} | "
            f"{image['question_count']} questions | "
            f"{image['visual_validation_status']}"
        )


if __name__ == "__main__":
    main()
