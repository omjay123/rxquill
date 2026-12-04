from typing import Any

from rxquill.services.image_understanding import ImageUnderstandingService


class ImageUnderstandingAgent:
    def __init__(
        self,
        service: ImageUnderstandingService | None = None,
    ):
        self.service = service or ImageUnderstandingService()

    def run(self, image_path: str) -> dict[str, Any]:
        result = self.service.analyze(image_path=image_path)

        return {
            "agent": "image_understanding",
            "image_path": result["image_path"],
            "model": result["model"],
            "analysis": result["analysis"],
        }
