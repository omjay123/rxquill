import json
import re
from pathlib import Path
from typing import Any

import ollama


class VLMClientError(RuntimeError):
    """Raised when the vision-language model cannot complete a request."""


class OllamaVLMClient:
    """Shared Ollama client for image-grounded reasoning tasks."""

    def __init__(
        self,
        model: str = "qwen3-vl:4b",
        host: str = "http://127.0.0.1:11434",
        timeout: float = 300.0,
        context_size: int = 8192,
        max_output_tokens: int = 4096,
    ):
        self.model = model
        self.host = host
        self.context_size = context_size
        self.max_output_tokens = max_output_tokens
        self.client = ollama.Client(host=host, timeout=timeout)

    def is_available(self) -> bool:
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def converse(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        temperature: float = 0.4,
    ) -> str:
        """Generate a text-only conversational response using Ollama."""

        if not messages:
            raise ValueError("At least one conversation message is required.")

        allowed_roles = {"user", "assistant"}
        normalized_messages = []

        for item in messages:
            role = item.get("role")
            content = item.get("content", "")

            if role not in allowed_roles:
                raise ValueError(f"Unsupported conversation role: {role}")
            if not isinstance(content, str) or not content.strip():
                continue

            normalized_messages.append({
                "role": role,
                "content": content.strip(),
            })

        if not normalized_messages:
            raise ValueError("The conversation contains no usable messages.")

        if system_prompt:
            normalized_messages.insert(0, {
                "role": "system",
                "content": system_prompt.strip(),
            })

        try:
            response = self.client.chat(
                model=self.model,
                messages=normalized_messages,
                think=False,
                options={
                    "temperature": temperature,
                    "num_ctx": self.context_size,
                    "num_predict": self.max_output_tokens,
                },
            )

            done_reason = getattr(response, "done_reason", None)
            if done_reason == "length":
                raise VLMClientError(
                    "The conversation response was truncated because it "
                    f"reached the output-token limit ({self.max_output_tokens})."
                )

            content = response.message.content

            if not content or not content.strip():
                raise VLMClientError(
                    "The model returned an empty conversation response."
                )

            return content.strip()

        except VLMClientError:
            raise
        except Exception as exc:
            raise VLMClientError(
                f"Text conversation failed using {self.model}: {exc}"
            ) from exc

    def analyze(
        self,
        image_path: str | Path,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> str:
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            chat_kwargs = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": [image_path.read_bytes()],
                    },
                ],
                "think": False,
                "options": {
                    "temperature": temperature,
                    "num_ctx": self.context_size,
                    "num_predict": self.max_output_tokens,
                },
            }

            # Native Ollama JSON mode is opt-in so existing agents
            # retain their current response behavior.
            if json_mode:
                chat_kwargs["format"] = "json"

            response = self.client.chat(**chat_kwargs)

            done_reason = getattr(response, "done_reason", None)

            if done_reason == "length":
                raise VLMClientError(
                    f"The VLM response was truncated because it reached "
                    f"the output-token limit ({self.max_output_tokens})."
                )

            content = response.message.content

            if not content or not content.strip():
                raise VLMClientError(
                    "The VLM returned an empty final response. "
                    "Internal reasoning is not treated as the answer."
                )

            return content.strip()

        except VLMClientError:
            raise
        except Exception as exc:
            raise VLMClientError(
                f"Vision analysis failed using {self.model}: {exc}"
            ) from exc

    def analyze_images(
        self,
        image_paths: list[str | Path],
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_output_tokens: int | None = None,
        context_size: int | None = None,
    ) -> str:
        """Analyze multiple images together in one VLM request."""

        if not image_paths:
            raise ValueError("At least one image is required.")

        paths = [Path(item).expanduser() for item in image_paths]

        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")

        try:
            chat_kwargs = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": [path.read_bytes() for path in paths],
                    },
                ],
                "think": False,
                "options": {
                    "temperature": temperature,
                    "num_ctx": context_size or self.context_size,
                    "num_predict": max_output_tokens or self.max_output_tokens,
                },
            }

            if json_mode:
                chat_kwargs["format"] = "json"

            response = self.client.chat(**chat_kwargs)

            done_reason = getattr(response, "done_reason", None)

            if done_reason == "length":
                limit = max_output_tokens or self.max_output_tokens
                raise VLMClientError(
                    f"The multi-image VLM response was truncated at "
                    f"the output-token limit ({limit})."
                )

            content = response.message.content

            if not content or not content.strip():
                raise VLMClientError(
                    "The VLM returned an empty multi-image response."
                )

            return content.strip()

        except VLMClientError:
            raise
        except Exception as exc:
            raise VLMClientError(
                f"Multi-image analysis failed using {self.model}: {exc}"
            ) from exc

    @staticmethod
    def parse_json(content: str) -> dict[str, Any]:
        """Parse a JSON object, including one wrapped in a Markdown code fence."""
        cleaned = content.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            result = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")

            if start == -1 or end <= start:
                raise VLMClientError("The model did not return a JSON object.")

            try:
                result = json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError as exc:
                raise VLMClientError(
                    f"The model returned invalid JSON: {exc}"
                ) from exc

        if not isinstance(result, dict):
            raise VLMClientError("Expected a JSON object from the model.")

        return result
