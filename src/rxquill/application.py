from pathlib import Path
from typing import Any
import sqlite3

from rxquill.agents.brand_inspection_agent import BrandInspectionAgent
from rxquill.agents.image_understanding_agent import ImageUnderstandingAgent
from rxquill.agents.medical_visual_inspection_agent import (
    MedicalVisualInspectionAgent,
)
from rxquill.agents.text_inspection_agent import TextInspectionAgent
from rxquill.core.data_loader import DataPackLoader
from rxquill.core.inspection_plan import (
    InspectionContext,
    InspectionPlanBuilder,
)
from rxquill.core.image_prompt_builder import ImagePromptBuilder
from rxquill.core.market_selector import MarketSelector
from rxquill.core.report_builder import InspectionReportBuilder
from rxquill.core.rule_registry import RuleRegistry
from rxquill.core.skill_registry import SkillRegistry
from rxquill.models.comfyui_client import ComfyUIClient
from rxquill.models.vlm_client import OllamaVLMClient
from rxquill.services.image_understanding import ImageUnderstandingService
from rxquill.services.localization_comparison import LocalizationComparisonService
from rxquill.services.benchmark_image_generation import BenchmarkImageGenerationService
from rxquill.workflows.image_inspection import ImageInspectionWorkflow
from rxquill.workflows.supervisor import RxQuillSupervisor
from langgraph.checkpoint.sqlite import SqliteSaver


class RxQuillApplication:
    """Composition root for image generation and pre-review inspection."""

    def __init__(
        self,
        project_root: Path | str | None = None,
        comfyui_base_url: str = "http://127.0.0.1:8188",
        ollama_host: str = "http://127.0.0.1:11434",
        vlm_model: str = "qwen3-vl:4b",
        generation_timeout: int = 900,
    ):
        self.project_root = Path(project_root or Path.cwd()).resolve()

        self.loader = DataPackLoader(self.project_root)
        self.rule_registry = RuleRegistry(self.loader)
        self.skill_registry = SkillRegistry(self.loader)

        config = self.loader.load_application_config()

        self.market_selector = MarketSelector(
            market_config=config["markets"],
            rule_config=config["rules"],
            rule_registry=self.rule_registry,
        )

        self.plan_builder = InspectionPlanBuilder(
            loader=self.loader,
            rule_registry=self.rule_registry,
            skill_registry=self.skill_registry,
            market_selector=self.market_selector,
        )

        self.vlm_client = OllamaVLMClient(
            model=vlm_model,
            host=ollama_host,
        )
        #
        # self.localization_comparison_service = LocalizationComparisonService(
        #     vlm_client=self.vlm_client,
        # )

        self.image_understanding_service = ImageUnderstandingService(
            vlm_client=self.vlm_client,
            skill_registry=self.skill_registry,
        )

        self.image_understanding_agent = ImageUnderstandingAgent(
            service=self.image_understanding_service,
        )

        self.text_inspection_agent = TextInspectionAgent(
            vlm_client=self.vlm_client,
            skill_registry=self.skill_registry,
            rule_registry=self.rule_registry,
            loader=self.loader,
        )

        self.brand_inspection_agent = BrandInspectionAgent(
            vlm_client=self.vlm_client,
            skill_registry=self.skill_registry,
            rule_registry=self.rule_registry,
            loader=self.loader,
        )

        self.medical_visual_inspection_agent = MedicalVisualInspectionAgent(
            vlm_client=self.vlm_client,
            skill_registry=self.skill_registry,
            rule_registry=self.rule_registry,
            loader=self.loader,
        )

        self.report_builder = InspectionReportBuilder(
            rule_registry=self.rule_registry,
        )

        self.inspection_workflow = ImageInspectionWorkflow(
            plan_builder=self.plan_builder,
            image_understanding_agent=self.image_understanding_agent,
            text_inspection_agent=self.text_inspection_agent,
            brand_inspection_agent=self.brand_inspection_agent,
            medical_visual_inspection_agent=self.medical_visual_inspection_agent,
            report_builder=self.report_builder,
        )

        # Persistent shared workflow memory for supervisor conversations.
        state_dir = self.project_root / "data" / "state"
        state_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = state_dir / "rxquill_checkpoints.sqlite"
        self.checkpoint_connection = sqlite3.connect(
            str(checkpoint_path),
            check_same_thread=False,
        )
        self.checkpointer = SqliteSaver(self.checkpoint_connection)
        self.checkpointer.setup()

        self.supervisor = RxQuillSupervisor(
            application=self,
            checkpointer=self.checkpointer,
        )

        self.comfyui_client = ComfyUIClient(
            base_url=comfyui_base_url,
            workflow_path=self.project_root / "configs" / "flux2_klein_api.json",
            edit_workflow_path=self.project_root / "configs" / "flux2_klein_image_edit_api.json",
            output_dir=self.project_root / "data" / "generated" / "images",
            timeout=generation_timeout,
        )

        # Benchmark image generation uses the same ComfyUI client
        # as ordinary image generation, with stable benchmark IDs.
        self.scene_specs = self.loader.load_scene_specs()
        self.image_prompt_builder = ImagePromptBuilder()
        self.benchmark_image_generation = BenchmarkImageGenerationService(
            scene_specs=self.scene_specs,
            comfyui_client=self.comfyui_client,
            image_prompt_builder=self.image_prompt_builder,
            project_root=self.project_root,
        )

    def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("Image generation prompt cannot be empty.")

        return self.comfyui_client.generate(
            prompt=prompt.strip(),
            width=width,
            height=height,
            seed=seed,
        )

    def generate_localized_image(
        self,
        source_image_path: str | Path,
        edit_prompt: str,
        seed: int | None = None,
        image_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a localized candidate by editing an existing source image."""

        if not edit_prompt or not edit_prompt.strip():
            raise ValueError("Localization edit prompt cannot be empty.")

        source_image = Path(source_image_path).expanduser().resolve()
        if not source_image.is_file():
            raise FileNotFoundError(
                f"Source image not found: {source_image}"
            )

        return self.comfyui_client.generate_from_image(
            source_image_path=source_image,
            prompt=edit_prompt.strip(),
            seed=seed,
            image_id=image_id,
        )

    def generate_benchmark_image(
        self,
        image_id: str,
        seed: int | None = None,
        width: int = 1024,
        height: int = 1024,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Generate one image from the versioned benchmark scene specs."""

        return self.benchmark_image_generation.generate_scene(
            image_id=image_id,
            seed=seed,
            width=width,
            height=height,
            overwrite=overwrite,
        )

    def generate_benchmark_dataset(
        self,
        seed: int | None = None,
        width: int = 1024,
        height: int = 1024,
        overwrite: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate all benchmark images in scene-specification order."""

        return self.benchmark_image_generation.generate_all(
            seed=seed,
            width=width,
            height=height,
            overwrite=overwrite,
        )

    def inspect_image(
        self,
        image_path: str | Path,
        context: InspectionContext,
    ):
        image = Path(image_path).expanduser().resolve()

        if not image.is_file():
            raise FileNotFoundError(f"Image not found: {image}")

        state = self.inspection_workflow.run(
            image_path=str(image),
            context=context,
        )

        return state["final_report"]

    def compare_localization(
        self,
        source_image_path: str | Path,
        target_image_path: str | Path,
        target_market: str,
        target_language: str,
        source_copy: str | None = None,
        target_copy: str | None = None,
        locked_invariants: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compare source and localized candidate images."""

        return self.localization_comparison_service.compare(
            source_image_path=source_image_path,
            target_image_path=target_image_path,
            target_market=target_market,
            target_language=target_language,
            source_copy=source_copy,
            target_copy=target_copy,
            locked_invariants=locked_invariants,
        )

    def generate_and_inspect(
        self,
        prompt: str,
        context: InspectionContext,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> dict[str, Any]:
        generation = self.generate_image(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
        )

        report = self.inspect_image(
            image_path=generation["image_path"],
            context=context,
        )

        return {
            "generation": generation,
            "report": report,
        }
