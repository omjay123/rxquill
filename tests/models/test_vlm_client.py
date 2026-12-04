from pathlib import Path
from types import SimpleNamespace

import pytest

from rxquill.models.vlm_client import (
    OllamaVLMClient,
    VLMClientError,
)


def make_response(content, done_reason="stop"):
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        done_reason=done_reason,
    )


def make_client(tmp_path, response):
    image_path = tmp_path / "test.png"
    image_path.write_bytes(b"fake image")

    client = OllamaVLMClient()
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return response

    client.client.chat = fake_chat

    return client, image_path, captured


def test_json_mode_requests_native_json_format(tmp_path):
    client, image_path, captured = make_client(
        tmp_path,
        make_response('{"answer": "A sink is visible."}'),
    )

    result = client.analyze(
        image_path=image_path,
        system_prompt="Return JSON.",
        user_prompt="Describe the image.",
        json_mode=True,
    )

    assert result == '{"answer": "A sink is visible."}'
    assert captured["format"] == "json"
    assert captured["think"] is False


def test_default_mode_does_not_force_json(tmp_path):
    client, image_path, captured = make_client(
        tmp_path,
        make_response("A sink is visible."),
    )

    result = client.analyze(
        image_path=image_path,
        system_prompt="Describe the image.",
        user_prompt="What is visible?",
    )

    assert result == "A sink is visible."
    assert "format" not in captured


def test_empty_response_is_rejected(tmp_path):
    client, image_path, _ = make_client(
        tmp_path,
        make_response(""),
    )

    with pytest.raises(VLMClientError, match="empty final response"):
        client.analyze(
            image_path=image_path,
            system_prompt="Return JSON.",
            user_prompt="Describe the image.",
            json_mode=True,
        )


def test_truncated_response_is_rejected(tmp_path):
    client, image_path, _ = make_client(
        tmp_path,
        make_response('{"answer":', done_reason="length"),
    )

    with pytest.raises(VLMClientError, match="truncated"):
        client.analyze(
            image_path=image_path,
            system_prompt="Return JSON.",
            user_prompt="Describe the image.",
            json_mode=True,
        )


def test_missing_image_is_rejected(tmp_path):
    client = OllamaVLMClient()

    with pytest.raises(FileNotFoundError):
        client.analyze(
            image_path=tmp_path / "missing.png",
            system_prompt="Return JSON.",
            user_prompt="Describe the image.",
            json_mode=True,
        )


def test_text_conversation_sends_messages_without_images(tmp_path):
    client = OllamaVLMClient()
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return make_response("Hello! How can I help?")

    client.client.chat = fake_chat

    result = client.converse(
        messages=[
            {"role": "user", "content": "Hi"},
        ],
        system_prompt="You are HealthVision AI.",
    )

    assert result == "Hello! How can I help?"
    assert captured["model"] == client.model
    assert captured["think"] is False
    assert captured["messages"] == [
        {"role": "system", "content": "You are HealthVision AI."},
        {"role": "user", "content": "Hi"},
    ]
    assert "images" not in str(captured["messages"])


def test_text_conversation_preserves_assistant_history(tmp_path):
    client = OllamaVLMClient()
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return make_response("RxQuill is a healthcare image platform.")

    client.client.chat = fake_chat

    result = client.converse(
        messages=[
            {"role": "user", "content": "What is RxQuill?"},
            {
                "role": "assistant",
                "content": "It supports healthcare image workflows.",
            },
            {"role": "user", "content": "Explain more."},
        ],
    )

    assert result == "RxQuill is a healthcare image platform."
    assert captured["messages"][-2]["role"] == "assistant"
    assert captured["messages"][-1]["content"] == "Explain more."


def test_text_conversation_rejects_empty_messages():
    client = OllamaVLMClient()

    with pytest.raises(ValueError, match="At least one"):
        client.converse(messages=[])


def test_text_conversation_rejects_truncated_response():
    client = OllamaVLMClient()
    client.client.chat = lambda **kwargs: make_response(
        "Incomplete response",
        done_reason="length",
    )

    with pytest.raises(VLMClientError, match="truncated"):
        client.converse(
            messages=[{"role": "user", "content": "Hi"}],
        )


def test_text_conversation_rejects_empty_response():
    client = OllamaVLMClient()
    client.client.chat = lambda **kwargs: make_response("")

    with pytest.raises(VLMClientError, match="empty conversation"):
        client.converse(
            messages=[{"role": "user", "content": "Hi"}],
        )
