from rxquill.agents.image_prompt_enhancement_agent import (
    ImagePromptEnhancementAgent,
)


class FakeVLM:
    model = "fake-qwen"

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def converse(self, messages, system_prompt=None, temperature=0.4):
        self.calls.append({
            "messages": messages,
            "system_prompt": system_prompt,
            "temperature": temperature,
        })
        if self.error:
            raise self.error
        return self.response


def test_enhances_prompt_and_preserves_original():
    client = FakeVLM(
        response="Photorealistic doctor-patient consultation, "
        "natural daylight, balanced composition."
    )
    agent = ImagePromptEnhancementAgent(client)

    result = agent.enhance("A doctor talking to a patient")

    assert result["original_prompt"] == "A doctor talking to a patient"
    assert result["enhanced_prompt"].startswith("Photorealistic")
    assert result["status"] == "ENHANCED"
    assert result["model"] == "fake-qwen"
    assert client.calls[0]["temperature"] == 0.2
    assert "unsupported medical claims" in client.calls[0]["system_prompt"]


def test_falls_back_to_original_when_model_fails():
    client = FakeVLM(error=RuntimeError("Ollama unavailable"))
    agent = ImagePromptEnhancementAgent(client)

    result = agent.enhance("A healthcare consultation")

    assert result["original_prompt"] == "A healthcare consultation"
    assert result["enhanced_prompt"] == "A healthcare consultation"
    assert result["status"] == "FALLBACK_ORIGINAL"
    assert "Ollama unavailable" in result["warning"]


def test_rejects_empty_prompt():
    agent = ImagePromptEnhancementAgent(FakeVLM())

    try:
        agent.enhance("   ")
    except ValueError as exc:
        assert "cannot be empty" in str(exc)
    else:
        raise AssertionError("Expected empty prompt to be rejected.")


def test_falls_back_when_model_returns_empty_prompt():
    agent = ImagePromptEnhancementAgent(FakeVLM(response="  "))

    result = agent.enhance("A healthcare consultation")

    assert result["enhanced_prompt"] == "A healthcare consultation"
    assert result["status"] == "FALLBACK_ORIGINAL"
