"""Compare original and localized candidate images using the shared VLM."""

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rxquill.core.localization import LocalizationComparisonResult
from rxquill.models.vlm_client import OllamaVLMClient


class LocalizationComparisonError(RuntimeError):
    """Raised when localization comparison cannot be completed."""


class LocalizationComparisonService:
    """Assess translation meaning and visual invariants across two images."""

    SYSTEM_PROMPT = """
You are the context-aware visual localization QA component of HealthVision AI.

You receive exactly two images:
IMAGE 1: original/source image.
IMAGE 2: proposed localized/target candidate.

Your task is to compare them. You are NOT being asked to create or edit an image.

Return exactly one JSON object with these fields:
status, summary, translation_assessment, invariant_assessment,
findings, evidence, limitations.

Allowed status values:
PASS, POTENTIAL_ISSUE, NEEDS_HUMAN_REVIEW, UNABLE_TO_VERIFY.

Each finding must contain:
rule_id, severity, status, title, explanation, evidence,
recommended_action.

Allowed rule IDs:
HV-LOC-001: translation changes meaning.
HV-LOC-002: medical or visual invariant changed.
HV-LOC-003: unrequested or stereotyped adaptation.

Allowed severity values:
Critical, Major, Warning, Advisory.

Rules:
- Compare only details that are visually supported.
- Assess visible text only when it is legible.
- Do not invent source text or target translations.
- Assess negation, qualifiers, medical meaning and implied claims.
- Check anatomy, orientation, device construction, clinical facts,
  key objects, scene relationships and approved brand identity.
- Identify unrequested changes to people, environment or context.
- Do not treat similar-looking images as proof of identical medical meaning.
- Do not claim regulatory, clinical, legal or brand approval.
- State uncertainty when text or visual details cannot be verified.
- Do not omit a material potential issue merely because confidence is low.
- Human review is mandatory for this comparison.
- Keep the JSON concise and directly evidence-based.
- Return no more than 3 material findings; do not create minor or duplicate findings.
- Keep summary and assessment fields to 1-2 short sentences each.
- Limit evidence and limitations to the most important points.
- Every finding must be concise but explain the specific visible difference.
"""

    def __init__(self, vlm_client: OllamaVLMClient):
        self.vlm = vlm_client

    def compare(
        self,
        source_image_path: str | Path,
        target_image_path: str | Path,
        target_market: str,
        target_language: str,
        source_copy: str | None = None,
        target_copy: str | None = None,
        locked_invariants: list[str] | None = None,
    ) -> dict[str, Any]:
        source = Path(source_image_path).expanduser().resolve()
        target = Path(target_image_path).expanduser().resolve()

        if not source.is_file():
            raise FileNotFoundError(f"Source image not found: {source}")

        if not target.is_file():
            raise FileNotFoundError(f"Target image not found: {target}")

        if not target_market or not target_market.strip():
            raise ValueError("Target market is required.")

        if not target_language or not target_language.strip():
            raise ValueError("Target language is required.")

        invariants = locked_invariants or []

        user_prompt = f"""
Compare IMAGE 1 (original) with IMAGE 2 (localized candidate).

TARGET MARKET: {target_market}
TARGET LANGUAGE / LOCALE: {target_language}

SOURCE APPROVED COPY:
{source_copy if source_copy else "Not supplied. Inspect only readable visible text."}

TARGET APPROVED COPY:
{target_copy if target_copy else "Not supplied. Inspect only readable visible text."}

LOCKED INVARIANTS:
{chr(10).join("- " + item for item in invariants) if invariants else "Use the standard medical and visual invariants defined in your instructions."}

Return the structured comparison JSON only.
"""

        try:
            response = self.vlm.analyze_images(
                image_paths=[source, target],
                system_prompt=self.SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                json_mode=True,
                max_output_tokens=6144,
                context_size=16384,
            )

            raw = self.vlm.parse_json(response)

            # Human review is a system-level invariant, not a model decision.
            raw["requires_human_review"] = True

            result = LocalizationComparisonResult.model_validate({
                **raw,
                "source_image_path": str(source),
                "target_image_path": str(target),
                "target_market": target_market.strip(),
                "target_language": target_language.strip(),
            })

            return result.model_dump(mode="json")

        except ValidationError as exc:
            raise LocalizationComparisonError(
                f"Invalid localization comparison result: {exc}"
            ) from exc

        except LocalizationComparisonError:
            raise

        except Exception as exc:
            raise LocalizationComparisonError(
                f"Localization comparison failed: {exc}"
            ) from exc
