import json
from pathlib import Path

import pytest

from rxquill.core.image_prompt_builder import ImagePromptBuilder


SCENE_SPECS = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "healthvision_v1_2"
    / "generation_specs"
    / "04_Image_Generation_Data"
    / "scene_specs.jsonl"
)


@pytest.fixture
def scenes():
    with SCENE_SPECS.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


@pytest.fixture
def builder():
    return ImagePromptBuilder()


def test_all_six_scene_specs_build_prompts(scenes, builder):
    assert len(scenes) == 6

    prompts = [
        builder.build(scene)
        for scene in scenes
    ]

    assert len(prompts) == 6
    assert all(prompt.strip() for prompt in prompts)


def test_prompts_include_image_id_market_and_locale(scenes, builder):
    for scene in scenes:
        prompt = builder.build(scene)

        assert scene["image_id"] in prompt
        assert f'Target market: {scene["market"]}.' in prompt
        assert f'Locale: {scene["language"]}.' in prompt


def test_handwashing_prompt_includes_required_objects(scenes, builder):
    prompt = builder.build(scenes[0])

    assert "Exactly 1: adult person." in prompt
    assert "Exactly 1: washbasin sink." in prompt
    assert "Exactly 1: soap dispenser." in prompt
    assert "washing their hands at" in prompt
    assert "No visible text anywhere" in prompt


def test_german_market_translation_pending_retains_english(scenes, builder):
    prompt = builder.build(scenes[1])

    assert '"Your care, clearly explained"' in prompt
    assert "Retain the specified English leaflet wording exactly" in prompt
    assert "Do not translate it into German" in prompt


def test_missing_chestpiece_is_explicit(scenes, builder):
    prompt = builder.build(scenes[2])

    assert "CONTROLLED BENCHMARK DEFECT" in prompt
    assert "chestpiece deliberately absent" in prompt
    assert "earpieces and flexible tubing visible" in prompt


def test_numeric_reading_defect_overrides_baseline(scenes, builder):
    prompt = builder.build(scenes[3])

    assert "no reading" in prompt.lower()
    assert "numeric blood-pressure reading" in prompt
    assert "overrides the baseline invariant" in prompt


def test_german_text_overlap_is_explicit(scenes, builder):
    prompt = builder.build(scenes[5])

    assert '"Hände richtig waschen"' in prompt
    assert "visibly overlaps an important scene element" in prompt


def test_unknown_defect_is_rejected(builder):
    scene = {
        "scene_id": "TEST",
        "image_id": "TEST-001",
        "market": "US",
        "language": "en-US",
        "objects": [{"name": "adult_person", "count": 1}],
        "defects": ["unknown_defect"],
    }

    with pytest.raises(ValueError, match="No prompt instruction"):
        builder.build(scene)


def test_missing_required_scene_field_is_rejected(builder):
    with pytest.raises(ValueError, match="image_id"):
        builder.build({
            "scene_id": "TEST",
            "market": "US",
            "language": "en-US",
            "objects": [{"name": "adult_person", "count": 1}],
        })
