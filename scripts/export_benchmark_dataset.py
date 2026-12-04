"""Export the canonical benchmark JSONL dataset to CSV."""

from pathlib import Path

from rxquill.core.benchmark_exporter import BenchmarkExporter
from rxquill.core.benchmark_repository import BenchmarkDatasetRepository


def main():
    project_root = Path(__file__).resolve().parents[1]

    repository = BenchmarkDatasetRepository(project_root=project_root)
    records = repository.load()

    if not records:
        raise SystemExit(
            "No benchmark records found. Build the dataset first."
        )

    output_path = (
        project_root
        / "data"
        / "generated"
        / "benchmark"
        / "benchmark_questions.csv"
    )

    exporter = BenchmarkExporter()
    exported_count = exporter.export_csv(records, output_path)

    print("\n===== BENCHMARK CSV EXPORT =====")
    print(f"Records exported: {exported_count}")
    print(f"CSV path: {output_path}")
    print(f"CSV size: {output_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
