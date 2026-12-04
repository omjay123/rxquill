from types import SimpleNamespace

from rxquill.application import RxQuillApplication


def make_application():
    app = object.__new__(RxQuillApplication)
    app.benchmark_image_generation = SimpleNamespace()
    return app


def test_generate_benchmark_image_delegates_to_service():
    app = make_application()
    expected = {"image_id": "HV-IMG-001", "generation_status": "GENERATED"}
    captured = {}

    def fake_generate_scene(**kwargs):
        captured.update(kwargs)
        return expected

    app.benchmark_image_generation.generate_scene = fake_generate_scene

    result = app.generate_benchmark_image(
        image_id="HV-IMG-001",
        seed=42,
        width=1024,
        height=768,
        overwrite=True,
    )

    assert result is expected
    assert captured == {
        "image_id": "HV-IMG-001",
        "seed": 42,
        "width": 1024,
        "height": 768,
        "overwrite": True,
    }


def test_generate_benchmark_dataset_delegates_to_service():
    app = make_application()
    expected = [{"image_id": "HV-IMG-001"}, {"image_id": "HV-IMG-002"}]
    captured = {}

    def fake_generate_all(**kwargs):
        captured.update(kwargs)
        return expected

    app.benchmark_image_generation.generate_all = fake_generate_all

    result = app.generate_benchmark_dataset(
        seed=123,
        width=1024,
        height=768,
        overwrite=False,
    )

    assert result is expected
    assert captured == {
        "seed": 123,
        "width": 1024,
        "height": 768,
        "overwrite": False,
    }
