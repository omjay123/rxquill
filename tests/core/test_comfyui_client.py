import json

import pytest

from rxquill.models.comfyui_client import ComfyUIClient


class FakeResponse:
    def __init__(self, payload=None, content=b"fake-png"):
        self.payload = payload or {}
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


@pytest.fixture
def client(tmp_path):
    workflow = {
        "76": {"inputs": {"value": "old prompt"}},
        "75:68": {"inputs": {"value": 1024}},
        "75:69": {"inputs": {"value": 1024}},
        "75:73": {"inputs": {"noise_seed": 123}},
        "9": {"inputs": {"filename_prefix": "old"}},
    }

    workflow_path = tmp_path / "workflow.json"
    workflow_path.write_text(json.dumps(workflow))

    return ComfyUIClient(
        workflow_path=workflow_path,
        output_dir=tmp_path / "images",
    )


def test_benchmark_workflow_uses_image_id_prefix(client):
    workflow, seed = client._build_workflow(
        prompt="A test scene",
        seed=42,
        image_id="HV-IMG-001",
    )

    assert workflow["76"]["inputs"]["value"] == "A test scene"
    assert workflow["75:73"]["inputs"]["noise_seed"] == 42
    assert workflow["9"]["inputs"]["filename_prefix"] == "HV-IMG-001"
    assert seed == 42


def test_generic_workflow_keeps_default_prefix(client):
    workflow, _ = client._build_workflow(
        prompt="A normal generation",
        seed=42,
    )

    assert workflow["9"]["inputs"]["filename_prefix"] == "RxQuill"


@pytest.mark.parametrize(
    "image_id",
    ["../escape", "HV/IMG/001", "HV IMG 001"],
)
def test_invalid_image_id_is_rejected(client, image_id):
    with pytest.raises(ValueError, match="Invalid image ID"):
        client._build_workflow(
            prompt="test",
            image_id=image_id,
        )


def test_benchmark_generation_saves_stable_filename(
    client,
    monkeypatch,
):
    submitted = {}

    def fake_post(url, json, timeout):
        submitted.update(json)
        return FakeResponse({"prompt_id": "prompt-123"})

    def fake_get(url, params=None, timeout=None):
        if "/history/" in url:
            return FakeResponse({
                "prompt-123": {
                    "outputs": {
                        "9": {
                            "images": [{
                                "filename": "HV-IMG-001_00001_.png",
                                "subfolder": "",
                                "type": "output",
                            }]
                        }
                    }
                }
            })

        if url.endswith("/view"):
            return FakeResponse(content=b"image-bytes")

        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(
        "rxquill.models.comfyui_client.requests.post",
        fake_post,
    )
    monkeypatch.setattr(
        "rxquill.models.comfyui_client.requests.get",
        fake_get,
    )

    result = client.generate(
        prompt="A test scene",
        seed=42,
        image_id="HV-IMG-001",
    )

    image_path = client.output_dir / "HV-IMG-001.png"

    assert image_path.is_file()
    assert image_path.read_bytes() == b"image-bytes"
    assert result["image_path"] == str(image_path)
    assert result["filename"] == "HV-IMG-001.png"
    assert result["comfyui_filename"] == "HV-IMG-001_00001_.png"
    assert result["seed"] == 42

    workflow = submitted["prompt"]
    assert workflow["9"]["inputs"]["filename_prefix"] == "HV-IMG-001"


def test_existing_benchmark_image_is_not_overwritten(client, monkeypatch):
    client.output_dir.mkdir(parents=True, exist_ok=True)
    image_path = client.output_dir / "HV-IMG-001.png"
    image_path.write_bytes(b"original")

    def unexpected_post(*args, **kwargs):
        raise AssertionError("ComfyUI must not be called.")

    monkeypatch.setattr(
        "rxquill.models.comfyui_client.requests.post",
        unexpected_post,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        client.generate(
            prompt="A test scene",
            image_id="HV-IMG-001",
        )

    assert image_path.read_bytes() == b"original"


def test_generic_generation_keeps_timestamp_filename(
    client,
    monkeypatch,
):
    def fake_post(url, json, timeout):
        return FakeResponse({"prompt_id": "prompt-456"})

    def fake_get(url, params=None, timeout=None):
        if "/history/" in url:
            return FakeResponse({
                "prompt-456": {
                    "outputs": {
                        "9": {
                            "images": [{
                                "filename": "RxQuill_00001_.png",
                                "type": "output",
                            }]
                        }
                    }
                }
            })

        return FakeResponse(content=b"generic-image")

    monkeypatch.setattr(
        "rxquill.models.comfyui_client.requests.post",
        fake_post,
    )
    monkeypatch.setattr(
        "rxquill.models.comfyui_client.requests.get",
        fake_get,
    )

    result = client.generate(
        prompt="A generic test image",
        seed=7,
    )

    assert result["filename"].startswith("rxquill_")
    assert result["filename"].endswith(".png")
    assert (client.output_dir / result["filename"]).is_file()
