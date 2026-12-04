"""Generate benchmark images from scene specifications and track provenance."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rxquill.core.image_prompt_builder import ImagePromptBuilder


class BenchmarkImageGenerationService:
    """Coordinate benchmark image generation and maintain its manifest."""

    MANIFEST_VERSION = "1.0"
    IMAGE_ID_PATTERN = re.compile(r"^HV-IMG-\d{3}$")

    def __init__(
        self,
        scene_specs: list[dict[str, Any]],
        comfyui_client,
        image_prompt_builder: ImagePromptBuilder,
        project_root: Path | str,
    ):
        self.scene_specs = scene_specs
        self.comfyui_client = comfyui_client
        self.prompt_builder = image_prompt_builder
        self.project_root = Path(project_root).resolve()

        self.image_dir = (
            self.project_root / "data" / "generated" / "images"
        )
        self.manifest_path = (
            self.project_root
            / "data"
            / "generated"
            / "benchmark"
            / "image_generation_manifest.json"
        )

        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

        self._validate_scene_specs()

    def _validate_scene_specs(self) -> None:
        seen_ids = set()

        for scene in self.scene_specs:
            image_id = scene.get("image_id")

            if not image_id or not self.IMAGE_ID_PATTERN.fullmatch(image_id):
                raise ValueError(
                    f"Invalid benchmark image ID: {image_id}"
                )

            if image_id in seen_ids:
                raise ValueError(
                    f"Duplicate benchmark image ID: {image_id}"
                )

            seen_ids.add(image_id)

    def _find_scene(self, image_id: str) -> dict[str, Any]:
        for scene in self.scene_specs:
            if scene["image_id"] == image_id:
                return scene

        raise KeyError(
            f"Image ID not found in scene specifications: {image_id}"
        )

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {
                "manifest_version": self.MANIFEST_VERSION,
                "dataset_name": "HealthVision AI Benchmark",
                "generation_status": "IN_PROGRESS",
                "image_count": 0,
                "images": [],
            }

        with self.manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        if manifest.get("manifest_version") != self.MANIFEST_VERSION:
            raise ValueError(
                "Unsupported image generation manifest version."
            )

        if not isinstance(manifest.get("images"), list):
            raise ValueError("Manifest images must be a list.")

        return manifest

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["image_count"] = len(manifest["images"])

        expected_ids = {
            scene["image_id"] for scene in self.scene_specs
        }
        generated_ids = {
            record["image_id"]
            for record in manifest["images"]
        }

        manifest["generation_status"] = (
            "COMPLETE"
            if expected_ids == generated_ids
            else "IN_PROGRESS"
        )

        temporary_path = self.manifest_path.with_suffix(
            ".json.tmp"
        )

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    manifest,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )
                file.write("\n")

            temporary_path.replace(self.manifest_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def _workflow_hash(self) -> str | None:
        workflow_path = getattr(
            self.comfyui_client,
            "workflow_path",
            None,
        )

        if workflow_path is None:
            return None

        workflow_path = Path(workflow_path)

        if not workflow_path.is_file():
            return None

        return hashlib.sha256(
            workflow_path.read_bytes()
        ).hexdigest()

    def generate_scene(
        self,
        image_id: str,
        seed: int | None = None,
        width: int = 1024,
        height: int = 1024,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Generate one benchmark image and record its provenance."""

        scene = self._find_scene(image_id)
        prompt = self.prompt_builder.build(scene)

        manifest = self._load_manifest()
        existing_records = {
            record["image_id"]: record
            for record in manifest["images"]
        }

        existing_record = existing_records.get(image_id)
        expected_path = self.image_dir / f"{image_id}.png"

        if expected_path.exists() and not overwrite:
            raise FileExistsError(
                f"Image already exists: {expected_path}. "
                "Inspect it first or explicitly request overwrite=True."
            )

        if existing_record and not overwrite:
            raise FileExistsError(
                f"Manifest already contains {image_id}. "
                "Use overwrite=True to regenerate it."
            )

        generation = self.comfyui_client.generate(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
            image_id=image_id,
            overwrite=overwrite,
        )

        generated_path = Path(generation["image_path"]).resolve()

        if not generated_path.is_file():
            raise FileNotFoundError(
                "ComfyUI reported generation success, but the image "
                f"file does not exist: {generated_path}"
            )

        if generated_path != expected_path.resolve():
            raise ValueError(
                "ComfyUI returned an unexpected image path. "
                f"Expected {expected_path}, received {generated_path}."
            )

        record = {
            "image_id": image_id,
            "scene_id": scene["scene_id"],
            "family": scene["family"],
            "market": scene["market"],
            "language": scene["language"],
            "reference_id": scene.get("reference_id"),
            "paired_with": scene.get("paired_with"),
            "image_path": str(
                generated_path.relative_to(self.project_root)
            ),
            "generation_status": "GENERATED",
            "visual_validation_status": "PENDING",
            "prompt": prompt,
            "seed": generation["seed"],
            "prompt_id": generation["prompt_id"],
            "comfyui_filename": generation["filename"],
            "width": width,
            "height": height,
            "workflow_sha256": self._workflow_hash(),
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        manifest["images"] = [
            item
            for item in manifest["images"]
            if item["image_id"] != image_id
        ]
        manifest["images"].append(record)
        manifest["images"].sort(
            key=lambda item: item["image_id"]
        )

        self._save_manifest(manifest)

        return record

    def generate_all(
        self,
        seed: int | None = None,
        width: int = 1024,
        height: int = 1024,
        overwrite: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate all scenes in specification order."""

        results = []

        for scene in self.scene_specs:
            result = self.generate_scene(
                image_id=scene["image_id"],
                seed=seed,
                width=width,
                height=height,
                overwrite=overwrite,
            )
            results.append(result)

        return results
