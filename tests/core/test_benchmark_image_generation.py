import json
from pathlib import Path

import pytest

from rxquill.core.image_prompt_builder import ImagePromptBuilder
from rxquill.services.benchmark_image_generation import (
    BenchmarkImageGenerationService,
)


def make_scene(image_id="HV-IMG-001"):
    return {
        "scene_id": "HV-SC-001",
        "image_id": image_id,
        "family": "B",
        "objects": [
            {"name": "adult_person", "count": 1},
            {"name": "sink", "count": 1},
            {"name": "soap_dispenser", "count": 1},
        ],
        "relations": [
            ["adult_person", "washing_hands_at", "sink"]
        ],
        "visible_text": [],
        "market": "US",
        "language": "en-US",
        "invariants": ["handwashing action", "sink", "soap dispenser"],
        "defects": [],
        "ground_truth": {
            "person_count": 1,
        },
    }


class FakeComfyUIClient:
    def __init__(self, project_root):
        self.output_dir = (
            project_root / "data" / "generated" / "images"
        )
        self.workflow_path = project_root / "workflow.json"
        self.workflow_path.write_text(
            '{"test": "workflow"}',
            encoding="utf-8",
        )
        self.calls = []

    def generate(
        self,
        prompt,
        width,
        height,
        seed,
        image_id,
        overwrite,
    ):
        self.calls.append({
            "prompt": prompt,
            "width": width,
            "height": height,
            "seed": seed,
            "image_id": image_id,
            "overwrite": overwrite,
        })

        self.output_dir.mkdir(parents=True, exist_ok=True)
        image_path = self.output_dir / f"{image_id}.png"
        image_path.write_bytes(b"fake-png-data")

        return {
            "prompt_id": "fake-prompt-123",
            "seed": seed if seed is not None else 12345,
            "image_path": str(image_path),
            "filename": f"{image_id}_00001_.png",
        }


@pytest.fixture
def service(tmp_path):
    client = FakeComfyUIClient(tmp_path)

    instance = BenchmarkImageGenerationService(
        scene_specs=[make_scene()],
        comfyui_client=client,
        image_prompt_builder=ImagePromptBuilder(),
        project_root=tmp_path,
    )

    return instance, client


def test_generate_scene_creates_image_and_manifest(service, tmp_path):
    instance, client = service

    result = instance.generate_scene(
        "HV-IMG-001",
        seed=42,
    )

    assert result["image_id"] == "HV-IMG-001"
    assert result["seed"] == 42
    assert result["generation_status"] == "GENERATED"
    assert result["visual_validation_status"] == "PENDING"
    assert result["prompt_id"] == "fake-prompt-123"

    assert (
        tmp_path / "data/generated/images/HV-IMG-001.png"
    ).is_file()

    manifest = json.loads(instance.manifest_path.read_text())

    assert manifest["image_count"] == 1
    assert manifest["generation_status"] == "COMPLETE"
    assert manifest["images"][0]["image_id"] == "HV-IMG-001"


def test_generation_passes_scene_prompt_to_comfyui(service):
    instance, client = service

    instance.generate_scene("HV-IMG-001", seed=42)

    assert len(client.calls) == 1
    assert "HV-IMG-001" in client.calls[0]["prompt"]
    assert "soap dispenser" in client.calls[0]["prompt"]


def test_existing_image_is_not_overwritten_by_default(service, tmp_path):
    instance, client = service

    image_path = (
        tmp_path / "data/generated/images/HV-IMG-001.png"
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(b"original")

    with pytest.raises(FileExistsError, match="already exists"):
        instance.generate_scene("HV-IMG-001")

    assert image_path.read_bytes() == b"original"
    assert client.calls == []


def test_duplicate_manifest_entry_requires_overwrite(service):
    instance, client = service

    instance.generate_scene("HV-IMG-001", seed=42)

    with pytest.raises(FileExistsError):
        instance.generate_scene("HV-IMG-001", seed=43)

    assert len(client.calls) == 1


def test_invalid_image_id_is_rejected(tmp_path):
    client = FakeComfyUIClient(tmp_path)

    with pytest.raises(ValueError, match="Invalid benchmark image ID"):
        BenchmarkImageGenerationService(
            scene_specs=[make_scene("INVALID-ID")],
            comfyui_client=client,
            image_prompt_builder=ImagePromptBuilder(),
            project_root=tmp_path,
        )


def test_unknown_scene_cannot_be_generated(service):
    instance, client = service

    with pytest.raises(KeyError, match="not found"):
        instance.generate_scene("HV-IMG-999")

    assert client.calls == []


def test_missing_generated_file_is_not_recorded(tmp_path):
    class BrokenClient(FakeComfyUIClient):
        def generate(self, **kwargs):
            return {
                "prompt_id": "fake",
                "seed": 123,
                "image_path": str(
                    self.output_dir / "HV-IMG-001.png"
                ),
                "filename": "HV-IMG-001.png",
            }

    client = BrokenClient(tmp_path)

    instance = BenchmarkImageGenerationService(
        scene_specs=[make_scene()],
        comfyui_client=client,
        image_prompt_builder=ImagePromptBuilder(),
        project_root=tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="does not exist"):
        instance.generate_scene("HV-IMG-001")

    assert not instance.manifest_path.exists()
