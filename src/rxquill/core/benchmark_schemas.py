"""Strict data contracts for the HealthVision visual benchmark."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)


class BenchmarkBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BenchmarkEvidenceRegion(BenchmarkBaseModel):
    """Normalized image coordinates, with origin at the top-left."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)
    coordinate_system: Literal["normalized_0_to_1"] = "normalized_0_to_1"

    @model_validator(mode="after")
    def validate_region_bounds(self):
        if self.x + self.width > 1:
            raise ValueError("Evidence region extends beyond the image width.")
        if self.y + self.height > 1:
            raise ValueError("Evidence region extends beyond the image height.")
        return self


class BenchmarkValidation(BenchmarkBaseModel):
    spec_valid: StrictBool
    render_matches_spec: StrictBool
    question_answerable: StrictBool
    answer_verified: StrictBool

    @model_validator(mode="after")
    def validate_verified_answer(self):
        if self.answer_verified and not all(
            [
                self.spec_valid,
                self.render_matches_spec,
                self.question_answerable,
            ]
        ):
            raise ValueError(
                "An answer cannot be verified unless the specification, "
                "render and question answerability are all validated."
            )
        return self


class BenchmarkModelPrediction(BenchmarkBaseModel):
    """Prediction fields remain empty until an evaluation is performed."""

    model_name: str | None = None
    answer: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence_regions: list[BenchmarkEvidenceRegion] = Field(
        default_factory=list
    )


class BenchmarkQuestionRecord(BenchmarkBaseModel):
    """One image-grounded question and its reference answer."""

    image_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    ground_truth: StrictStr | StrictInt | StrictFloat | StrictBool
    answer_source: Literal[
        "scene_spec",
        "deterministic_validator",
        "human_annotation",
    ]
    evidence_regions: list[BenchmarkEvidenceRegion] = Field(
        default_factory=list
    )
    validation: BenchmarkValidation
    model_prediction: BenchmarkModelPrediction = Field(
        default_factory=BenchmarkModelPrediction
    )
