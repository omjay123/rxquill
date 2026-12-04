"""Validated JSONL storage for the HealthVision benchmark dataset."""

import json
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from rxquill.core.benchmark_schemas import BenchmarkQuestionRecord


class BenchmarkDatasetRepository:
    """Persists validated benchmark question records as JSONL."""

    def __init__(
        self,
        dataset_path: Path | str | None = None,
        project_root: Path | str | None = None,
    ):
        root = Path(project_root or Path.cwd()).resolve()

        self.dataset_path = Path(
            dataset_path
            or root / "data" / "generated" / "benchmark"
            / "benchmark_questions.jsonl"
        ).resolve()

    @staticmethod
    def _validate_records(
        records: Iterable[BenchmarkQuestionRecord | dict],
    ) -> list[BenchmarkQuestionRecord]:
        validated = []
        seen_ids = set()

        for index, record in enumerate(records, start=1):
            try:
                item = (
                    record
                    if isinstance(record, BenchmarkQuestionRecord)
                    else BenchmarkQuestionRecord.model_validate(record)
                )
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid benchmark record at position {index}: {exc}"
                ) from exc

            if item.question_id in seen_ids:
                raise ValueError(
                    f"Duplicate question_id in dataset: {item.question_id}"
                )

            seen_ids.add(item.question_id)
            validated.append(item)

        return validated

    def save(
        self,
        records: Iterable[BenchmarkQuestionRecord | dict],
    ) -> int:
        """Validate and atomically replace the complete dataset."""

        validated = self._validate_records(records)
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = self.dataset_path.with_suffix(
            self.dataset_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                for record in validated:
                    payload = record.model_dump(mode="json")
                    file.write(
                        json.dumps(payload, ensure_ascii=False) + "\n"
                    )

            temporary_path.replace(self.dataset_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return len(validated)

    def load(self) -> list[BenchmarkQuestionRecord]:
        """Load and validate every record in the JSONL dataset."""

        if not self.dataset_path.exists():
            return []

        records = []
        seen_ids = set()

        with self.dataset_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    payload = json.loads(line)
                    record = BenchmarkQuestionRecord.model_validate(payload)
                except (json.JSONDecodeError, ValidationError) as exc:
                    raise ValueError(
                        f"Invalid benchmark data at "
                        f"{self.dataset_path}:{line_number}: {exc}"
                    ) from exc

                if record.question_id in seen_ids:
                    raise ValueError(
                        f"Duplicate question_id at line {line_number}: "
                        f"{record.question_id}"
                    )

                seen_ids.add(record.question_id)
                records.append(record)

        return records

    def append(
        self,
        record: BenchmarkQuestionRecord | dict,
    ) -> int:
        """Append one validated record without overwriting existing data."""

        existing = self.load()
        new_record = self._validate_records([record])[0]

        existing_ids = {item.question_id for item in existing}
        if new_record.question_id in existing_ids:
            raise ValueError(
                f"question_id already exists: {new_record.question_id}"
            )

        return self.save([*existing, new_record])

    def count(self) -> int:
        """Return the number of validated records currently stored."""

        return len(self.load())
