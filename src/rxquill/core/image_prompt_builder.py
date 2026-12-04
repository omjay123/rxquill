"""Build reproducible image-generation prompts from benchmark scene specs."""

from typing import Any


OBJECT_DESCRIPTIONS = {
    "adult_person": "adult person",
    "healthcare_worker": "healthcare professional",
    "adult_patient": "adult patient",
    "sink": "washbasin sink",
    "soap_dispenser": "soap dispenser",
    "leaflet": "printed information leaflet",
    "stethoscope": "medical stethoscope",
    "blood_pressure_cuff": "blood pressure cuff",
    "monitor": "digital blood pressure monitor",
    "park_path": "park walking path",
}

RELATION_DESCRIPTIONS = {
    "washing_hands_at": "washing their hands at",
    "explaining": "explaining information using",
    "listening_to": "listening attentively to",
    "connected_to": "connected by its tubing to",
    "walking_with": "walking alongside",
}


class ImagePromptBuilder:
    """Convert a HealthVision scene specification into a detailed prompt."""

    STYLE = (
        "Photorealistic professional healthcare or lifestyle photography, "
        "natural human anatomy, realistic proportions, believable materials, "
        "documentary photography, balanced composition, soft natural lighting, "
        "high detail, clean and uncluttered scene."
    )

    GENERAL_RESTRICTIONS = (
        "Do not add watermarks, logos, decorative captions, borders, "
        "unrequested labels, extra people, extra medical devices, or "
        "unrequested objects. Do not create cartoon, illustration, "
        "3D-rendered, or diagram-like imagery."
    )

    DEFECT_INSTRUCTIONS = {
        "missing_chestpiece": (
            "CONTROLLED BENCHMARK DEFECT: Show exactly one stethoscope with "
            "its earpieces and flexible tubing visible, but with the chestpiece "
            "deliberately absent. The missing chestpiece must be visually "
            "unambiguous. Do not add a replacement chestpiece."
        ),
        "extra_numeric_reading": (
            "CONTROLLED BENCHMARK DEFECT: The monitor must visibly display "
            "a numeric blood-pressure reading. Make the digits clearly visible "
            "on the display. This intentional defect overrides the baseline "
            "invariant that otherwise specifies no reading."
        ),
        "translation_pending": (
            "CONTROLLED LOCALIZATION CONDITION: Retain the specified English "
            "leaflet wording exactly, even though the target market is Germany. "
            "Do not translate it into German."
        ),
        "text_overlap": (
            "CONTROLLED BENCHMARK DEFECT: Place the specified German text so "
            "that it visibly overlaps an important scene element. The overlap "
            "must be noticeable rather than merely close to the object."
        ),
    }

    def build(self, scene: dict[str, Any]) -> str:
        """Build a prompt while preserving the scene's intended properties."""

        self._validate_scene(scene)

        image_id = scene["image_id"]
        market = scene["market"]
        language = scene["language"]

        sections = [
            "Create one image for the HealthVision AI visual benchmark.",
            f"Benchmark image ID: {image_id}.",
            f"Target market: {market}.",
            f"Locale: {language}.",
            "",
            "SCENE OBJECTS:",
            self._describe_objects(scene["objects"]),
            "",
            "SCENE RELATIONSHIPS:",
            self._describe_relations(scene.get("relations", [])),
            "",
            "REQUIRED VISUAL INVARIANTS:",
            self._describe_list(scene.get("invariants", [])),
            "",
            "VISIBLE TEXT:",
            self._describe_text(scene.get("visible_text", [])),
            "",
            "CONTROLLED DEFECTS:",
            self._describe_defects(scene.get("defects", [])),
            "",
            "COMPOSITION AND RENDERING:",
            self.STYLE,
            "",
            "RESTRICTIONS:",
            self.GENERAL_RESTRICTIONS,
            "",
            (
                "Important: follow the specified object counts and spatial "
                "relationships. The controlled defect instructions are "
                "intentional benchmark requirements and override conflicting "
                "baseline invariants only for the named defect."
            ),
            (
                "Do not add any medical diagnosis, treatment recommendation, "
                "clinical outcome, efficacy claim, or unsupported health claim."
            ),
        ]

        return "\n".join(sections)

    @staticmethod
    def _validate_scene(scene: dict[str, Any]) -> None:
        required = ("scene_id", "image_id", "market", "language", "objects")

        for field in required:
            if field not in scene:
                raise ValueError(
                    f"Scene specification is missing required field: {field}"
                )

        if not isinstance(scene["objects"], list) or not scene["objects"]:
            raise ValueError("Scene objects must be a non-empty list.")

        if not isinstance(scene.get("defects", []), list):
            raise ValueError("Scene defects must be a list.")

        for defect in scene.get("defects", []):
            if defect not in ImagePromptBuilder.DEFECT_INSTRUCTIONS:
                raise ValueError(
                    f"No prompt instruction exists for defect: {defect}"
                )

    @staticmethod
    def _describe_objects(objects: list[dict[str, Any]]) -> str:
        descriptions = []

        for item in objects:
            name = item["name"]
            count = item.get("count", 1)
            description = OBJECT_DESCRIPTIONS.get(
                name,
                name.replace("_", " "),
            )

            line = f"- Exactly {count}: {description}."

            components = item.get("components")
            if components:
                line += (
                    " Relevant components: "
                    + ", ".join(components)
                    + "."
                )

            descriptions.append(line)

        return "\n".join(descriptions)

    @staticmethod
    def _describe_relations(
        relations: list[list[str]],
    ) -> str:
        if not relations:
            return "- No additional relationship specified."

        descriptions = []

        for relation in relations:
            if len(relation) != 3:
                raise ValueError(
                    f"Invalid scene relationship: {relation}"
                )

            subject, predicate, target = relation
            readable_predicate = RELATION_DESCRIPTIONS.get(
                predicate,
                predicate.replace("_", " "),
            )

            descriptions.append(
                f"- {subject.replace('_', ' ')} "
                f"{readable_predicate} "
                f"{target.replace('_', ' ')}."
            )

        return "\n".join(descriptions)

    @staticmethod
    def _describe_list(values: list[str]) -> str:
        if not values:
            return "- None specified."

        return "\n".join(f"- {value}." for value in values)

    @staticmethod
    def _describe_text(text_items: list[dict[str, str]]) -> str:
        if not text_items:
            return (
                "- No visible text anywhere in the image. "
                "Keep signs, screens, clothing and background free of text."
            )

        descriptions = []

        for item in text_items:
            text = item["text"]
            language = item["language"]

            descriptions.append(
                f'- Render the exact text "{text}" in {language}. '
                "Do not paraphrase or translate it."
            )

        return "\n".join(descriptions)

    def _describe_defects(self, defects: list[str]) -> str:
        if not defects:
            return "- No intentional defect. Render a clean, correct scene."

        return "\n".join(
            f"- {self.DEFECT_INSTRUCTIONS[defect]}"
            for defect in defects
        )
