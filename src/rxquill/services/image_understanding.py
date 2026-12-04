from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rxquill.core.data_loader import DataPackLoader
from rxquill.core.schemas import (
    ImageQuestionAnswerResult,
    ImageUnderstandingResult,
)
from rxquill.core.skill_registry import SkillRegistry
from rxquill.models.vlm_client import OllamaVLMClient


class ImageUnderstandingError(Exception):
    """Raised when image understanding fails."""


class ImageUnderstandingService:
    def __init__(
        self,
        vlm_client: OllamaVLMClient | None = None,
        skill_registry: SkillRegistry | None = None,
    ):
        loader = DataPackLoader()

        self.vlm = vlm_client or OllamaVLMClient()
        self.skills = skill_registry or SkillRegistry(loader)

    def analyze(
        self,
        image_path: str,
        question: str | None = None,
    ) -> dict[str, Any]:

        path = Path(image_path).expanduser().resolve()

        if not path.is_file():
            raise ImageUnderstandingError(f"Image not found: {path}")

        try:
            skill = self.skills.get("SKILL_IMAGE_GROUNDED_QA")
        except KeyError as exc:
            raise ImageUnderstandingError(str(exc)) from exc

        if question:
            system_prompt = """
You are the image question-answering component of HealthVision AI.

Answer only from visible image evidence.
Return one JSON object containing exactly these fields:
answer, status, evidence, uncertainties, requires_human_review.

Rules:
- answer must directly address the question.
- status may be a short assessment or null.
- evidence and uncertainties must be arrays of strings.
- requires_human_review must be a boolean.
- Do not invent evidence or claim unreadable text is legible.
- Do not confirm a person's occupation from appearance alone.
- Do not diagnose or infer medical conditions.
- Use human review for important details that cannot be verified.
"""
            response_schema = ImageQuestionAnswerResult

        else:
            system_prompt = """
You are the image understanding component of HealthVision AI.

Describe only what is visually supported.
Return one JSON object containing exactly these fields:
scene_description, people, objects, actions, environment,
visible_text, uncertainties, answer.

Rules:
- people must be an array of objects containing
  visible_description, possible_role and role_basis.
- objects, actions, visible_text and uncertainties must be arrays.
- Use null for roles that cannot reasonably be inferred.
- Do not invent observations, diagnose people or claim compliance.
- Report visible text only when it can be read.
"""
            response_schema = ImageUnderstandingResult

        user_prompt = f"""
Apply these reusable skill instructions:
{skill.instructions}

Question:
{question or "Describe the image and its visible contents."}

Inspect the supplied image. Return the requested JSON object only.
"""

        try:
            response = self.vlm.analyze(
                image_path=str(path),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
                json_mode=True,
            )

            raw_result = self.vlm.parse_json(response)
            validated = response_schema.model_validate(raw_result)

            return {
                "image_path": str(path),
                "question": question,
                "analysis": validated.model_dump(mode="json"),
                "model": self.vlm.model,
            }

        except ValidationError as exc:
            raise ImageUnderstandingError(
                f"Invalid image analysis structure: {exc}"
            ) from exc

        except ImageUnderstandingError:
            raise

        except Exception as exc:
            raise ImageUnderstandingError(
                f"Image analysis failed: {exc}"
            ) from exc
