"""Build image-family metadata linked to benchmark QA records."""

import json
from pathlib import Path
from typing import Iterable

from rxquill.core.benchmark_schemas import BenchmarkQuestionRecord


class BenchmarkMetadataExporter:
    """Exports scene metadata and its related benchmark questions."""

    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

    def __init__(self, project_root: Path | str):
        self.project_root = Path(project_root)
        self.image_dir = self.project_root / "data" / "generated" / "images"
        self.manifest_path = (
            self.project_root
            / "data"
            / "generated"
            / "benchmark"
            / "image_generation_manifest.json"
        )

    def _find_image(self, image_id: str):
        """Find an image only when its filename matches the image ID."""

        for extension in self.IMAGE_EXTENSIONS:
            candidate = self.image_dir / f"{image_id}{extension}"
            if candidate.is_file():
                return candidate

        return None

    def _load_manifest_images(self) -> dict:
        """Load image-level generation and visual-review information."""

        if not self.manifest_path.is_file():
            return {}

        manifest = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )

        return {
            image["image_id"]: image
            for image in manifest.get("images", [])
        }

    def build_metadata(
        self,
        scene_specs: list[dict],
        records: Iterable[BenchmarkQuestionRecord],
    ) -> dict:
        """Combine scene specifications, QA records and review metadata."""

        records_by_image = {}

        for record in records:
            records_by_image.setdefault(record.image_id, []).append(record)

        manifest_images = self._load_manifest_images()
        images = []

        for scene in scene_specs:
            image_id = scene["image_id"]
            image_path = self._find_image(image_id)
            questions = records_by_image.get(image_id, [])
            manifest_record = manifest_images.get(image_id, {})

            if image_path is None:
                generation_status = "NOT_GENERATED"
                image_path_value = None
            else:
                generation_status = "GENERATED"
                image_path_value = str(
                    image_path.relative_to(self.project_root)
                )

            verified_count = sum(
                question.validation.answer_verified
                for question in questions
            )

            visual_status = manifest_record.get(
                "visual_validation_status", "PENDING"
            )
            visual_review = manifest_record.get("visual_review")

            images.append({
                "image_id": image_id,
                "scene_id": scene["scene_id"],
                "family": scene["family"],
                "market": scene["market"],
                "language": scene["language"],
                "reference_id": scene.get("reference_id"),
                "paired_with": scene.get("paired_with"),
                "image_path": image_path_value,
                "generation_status": generation_status,
                "visual_validation_status": visual_status,
                "visual_review": visual_review,
                "objects": scene.get("objects", []),
                "relations": scene.get("relations", []),
                "visible_text": scene.get("visible_text", []),
                "invariants": scene.get("invariants", []),
                "defects": scene.get("defects", []),
                "ground_truth": scene.get("ground_truth", {}),
                "question_ids": [
                    question.question_id for question in questions
                ],
                "question_count": len(questions),
                "verified_question_count": verified_count,
                "pending_question_count": len(questions) - verified_count,
            })

        total_questions = sum(
            image["question_count"] for image in images
        )
        verified_questions = sum(
            image["verified_question_count"] for image in images
        )

        visually_validated = sum(
            image["visual_validation_status"]
            == "HUMAN_VISUAL_REVIEW_PASSED"
            for image in images
        )

        return {
            "dataset_name": "HealthVision AI Benchmark",
            "dataset_version": "1.0-draft",
            "metadata_status": "DRAFT",
            "image_count": len(images),
            "question_count": total_questions,
            "visually_validated_image_count": visually_validated,
            "verified_question_count": verified_questions,
            "pending_question_count": (
                total_questions - verified_questions
            ),
            "images": images,
        }

    def export_json(self, metadata: dict, output_path: Path | str):
        """Write metadata JSON atomically."""

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = output_path.with_suffix(
            output_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    metadata,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )
                file.write("\n")

            temporary_path.replace(output_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return output_path
