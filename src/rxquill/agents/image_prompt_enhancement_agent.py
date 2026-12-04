"""LLM-assisted enhancement of ordinary image-generation prompts."""

from typing import Any


class ImagePromptEnhancementAgent:
    """Turn a user's image request into a detailed generation prompt."""

    SYSTEM_PROMPT = """
You are RxQuill's healthcare image-generation prompt enhancement agent.

Your task is to rewrite the user's request into one clear, detailed prompt
suitable for FLUX.2 Klein image generation.

Preserve the user's exact intent. Improve visual specificity, composition,
subject descriptions, setting, camera perspective, lighting, realism and
visual coherence.

Healthcare visual safeguards:
- Do not invent diagnoses, treatment recommendations, clinical outcomes,
  efficacy claims, statistics, or unsupported medical claims.
- Do not add drug names, medical devices, logos, labels, or branding unless
  the user explicitly requests them.
- Do not add visible text, captions, signage, or watermarks unless requested.
- Depict people respectfully, with realistic anatomy and proportions.
- Do not change the requested number of people or important objects.
- Do not introduce unnecessary medical equipment.
- Do not turn a requested photograph into an illustration or diagram.
- If the request is not healthcare-related, preserve its subject and intent
  without forcing healthcare elements into it.

Return ONLY the final image-generation prompt.
Do not include explanations, headings, quotation marks, or commentary.
"""

    def __init__(self, vlm_client: Any):
        self.vlm_client = vlm_client

    def enhance(self, user_prompt: str) -> dict[str, str]:
        """Enhance a user prompt, safely falling back to the original."""

        original = str(user_prompt or "").strip()
        if not original:
            raise ValueError("Image prompt cannot be empty.")

        try:
            enhanced = self.vlm_client.converse(
                messages=[{"role": "user", "content": original}],
                system_prompt=self.SYSTEM_PROMPT,
                temperature=0.2,
            )

            enhanced = str(enhanced or "").strip()
            enhanced = enhanced.strip("\"'")

            if enhanced.lower().startswith("enhanced prompt:"):
                enhanced = enhanced[len("enhanced prompt:"):].strip()

            if not enhanced or len(enhanced) > 8000:
                raise ValueError("The enhanced prompt was empty or too long.")

            return {
                "original_prompt": original,
                "enhanced_prompt": enhanced,
                "status": "ENHANCED",
                "model": str(getattr(self.vlm_client, "model", "unknown")),
            }

        except Exception as exc:
            return {
                "original_prompt": original,
                "enhanced_prompt": original,
                "status": "FALLBACK_ORIGINAL",
                "model": str(getattr(self.vlm_client, "model", "unknown")),
                "warning": str(exc),
            }
