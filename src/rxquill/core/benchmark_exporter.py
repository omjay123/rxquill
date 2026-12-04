"""Export validated benchmark records into spreadsheet-friendly formats."""

import csv
import json
from pathlib import Path
from typing import Iterable

from rxquill.core.benchmark_schemas import BenchmarkQuestionRecord


class BenchmarkExporter:
    """Exports benchmark records without changing the canonical JSONL data."""

    CSV_FIELDS = [
        "image_id",
        "question_id",
        "question",
        "ground_truth",
        "ground_truth_type",
        "answer_source",
        "evidence_regions",
        "spec_valid",
        "render_matches_spec",
        "question_answerable",
        "answer_verified",
        "validation_status",
        "model_name",
        "model_answer",
        "model_confidence",
        "model_evidence_regions",
    ]

    def export_csv(
        self,
        records: Iterable[BenchmarkQuestionRecord],
        output_path: Path | str,
    ) -> int:
        """Export benchmark records to UTF-8 CSV, suitable for spreadsheets."""

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        rows = []

        for record in records:
            validation = record.validation
            prediction = record.model_prediction

            rows.append({
                "image_id": record.image_id,
                "question_id": record.question_id,
                "question": record.question,
                "ground_truth": record.ground_truth,
                "ground_truth_type": type(record.ground_truth).__name__,
                "answer_source": record.answer_source,
                "evidence_regions": json.dumps(
                    [
                        region.model_dump(mode="json")
                        for region in record.evidence_regions
                    ],
                    ensure_ascii=False,
                ),
                "spec_valid": validation.spec_valid,
                "render_matches_spec": validation.render_matches_spec,
                "question_answerable": validation.question_answerable,
                "answer_verified": validation.answer_verified,
                "validation_status": (
                    "VERIFIED"
                    if validation.answer_verified
                    else "PENDING_VISUAL_VALIDATION"
                ),
                "model_name": prediction.model_name or "",
                "model_answer": prediction.answer or "",
                "model_confidence": (
                    prediction.confidence
                    if prediction.confidence is not None
                    else ""
                ),
                "model_evidence_regions": json.dumps(
                    [
                        region.model_dump(mode="json")
                        for region in prediction.evidence_regions
                    ],
                    ensure_ascii=False,
                ),
            })

        temporary_path = output_path.with_suffix(
            output_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open(
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=self.CSV_FIELDS,
                    extrasaction="raise",
                )
                writer.writeheader()
                writer.writerows(rows)

            temporary_path.replace(output_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return len(rows)
