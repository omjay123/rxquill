from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rxquill.agents.brand_inspection_agent import BrandInspectionAgent
from rxquill.agents.image_understanding_agent import ImageUnderstandingAgent
from rxquill.agents.medical_visual_inspection_agent import (
    MedicalVisualInspectionAgent,
)
from rxquill.agents.text_inspection_agent import TextInspectionAgent
from rxquill.core.inspection_plan import (
    InspectionContext,
    InspectionPlan,
    InspectionPlanBuilder,
)
from rxquill.core.report_builder import InspectionReportBuilder
from rxquill.core.schemas import (
    AgentExecution,
    AgentExecutionStatus,
    CheckResult,
    InspectionReport,
)


class InspectionWorkflowState(TypedDict, total=False):
    image_path: str
    context: InspectionContext
    plan: InspectionPlan
    image_understanding: dict[str, Any]
    text_inspection: CheckResult | None
    brand_inspection: CheckResult | None
    medical_visual_inspection: CheckResult | None
    execution_trace: list[AgentExecution]
    final_report: InspectionReport


class ImageInspectionWorkflow:
    def __init__(
        self,
        plan_builder: InspectionPlanBuilder,
        image_understanding_agent: ImageUnderstandingAgent,
        text_inspection_agent: TextInspectionAgent | None = None,
        brand_inspection_agent: BrandInspectionAgent | None = None,
        medical_visual_inspection_agent: MedicalVisualInspectionAgent | None = None,
        report_builder: InspectionReportBuilder | None = None,
    ):
        self.plan_builder = plan_builder
        self.image_understanding_agent = image_understanding_agent
        self.text_inspection_agent = text_inspection_agent
        self.brand_inspection_agent = brand_inspection_agent
        self.medical_visual_inspection_agent = medical_visual_inspection_agent
        self.report_builder = report_builder or InspectionReportBuilder()
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(InspectionWorkflowState)

        workflow.add_node("build_inspection_plan", self._build_inspection_plan)
        workflow.add_node("understand_image", self._understand_image)
        workflow.add_node("inspect_text", self._inspect_text)
        workflow.add_node("inspect_brand", self._inspect_brand)
        workflow.add_node("inspect_medical_visual", self._inspect_medical_visual)
        workflow.add_node("build_inspection_report", self._build_inspection_report)

        workflow.add_edge(START, "build_inspection_plan")
        workflow.add_edge("build_inspection_plan", "understand_image")
        workflow.add_edge("understand_image", "inspect_text")
        workflow.add_edge("inspect_text", "inspect_brand")
        workflow.add_edge("inspect_brand", "inspect_medical_visual")
        workflow.add_edge("inspect_medical_visual", "build_inspection_report")
        workflow.add_edge("build_inspection_report", END)

        return workflow.compile()

    @staticmethod
    def _add_execution(
        state: InspectionWorkflowState,
        agent: str,
        status: AgentExecutionStatus,
        rule_ids: list[str] | None = None,
        check_id: str | None = None,
        message: str | None = None,
    ) -> list[AgentExecution]:
        trace = list(state.get("execution_trace", []))

        trace.append(
            AgentExecution(
                agent=agent,
                status=status,
                selected_rule_ids=rule_ids or [],
                check_id=check_id,
                message=message,
                completed_at=datetime.now(timezone.utc),
            )
        )

        return trace

    def _build_inspection_plan(
        self,
        state: InspectionWorkflowState,
    ) -> dict[str, Any]:
        image_path = Path(state["image_path"]).expanduser().resolve()

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        plan = self.plan_builder.build(state["context"])

        return {
            "image_path": str(image_path),
            "plan": plan,
            "execution_trace": [],
        }

    def _understand_image(
        self,
        state: InspectionWorkflowState,
    ) -> dict[str, Any]:
        agent_name = "image_understanding"

        try:
            result = self.image_understanding_agent.run(state["image_path"])
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SUCCEEDED,
                message="Image understanding completed.",
            )
            return {
                "image_understanding": result,
                "execution_trace": trace,
            }

        except Exception as exc:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.FAILED,
                message=str(exc),
            )
            return {
                "image_understanding": {},
                "execution_trace": trace,
            }

    @staticmethod
    def _selected_rule_ids(plan: Any, prefix: str) -> list[str]:
        if isinstance(plan, dict):
            selected_rule_ids = plan.get("selected_rule_ids", [])
        else:
            selected_rule_ids = getattr(plan, "selected_rule_ids", [])

        return [
            rule_id for rule_id in selected_rule_ids
            if rule_id.startswith(prefix)
        ]

    def _inspect_text(
        self,
        state: InspectionWorkflowState,
    ) -> dict[str, Any]:
        agent_name = "text_inspection"
        rule_ids = self._selected_rule_ids(state["plan"], "HV-TXT-")

        if not rule_ids:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SKIPPED,
                message="No text inspection rules were selected.",
            )
            return {
                "text_inspection": None,
                "execution_trace": trace,
            }

        if self.text_inspection_agent is None:
            raise RuntimeError(
                "Text rules were selected, but no TextInspectionAgent "
                "was provided to the workflow."
            )

        try:
            result = self.text_inspection_agent.run(
                image_path=state["image_path"],
                rule_ids=rule_ids,
                expected_language=state["context"].language,
            )
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SUCCEEDED,
                rule_ids,
                result.check_id,
            )
            return {
                "text_inspection": result,
                "execution_trace": trace,
            }

        except Exception as exc:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.FAILED,
                rule_ids,
                message=str(exc),
            )
            return {
                "text_inspection": None,
                "execution_trace": trace,
            }

    def _inspect_brand(
        self,
        state: InspectionWorkflowState,
    ) -> dict[str, Any]:
        agent_name = "brand_inspection"
        rule_ids = self._selected_rule_ids(state["plan"], "HV-BRD-")

        if not rule_ids:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SKIPPED,
                message="No brand inspection rules were selected.",
            )
            return {
                "brand_inspection": None,
                "execution_trace": trace,
            }

        if self.brand_inspection_agent is None:
            raise RuntimeError(
                "Brand rules were selected, but no BrandInspectionAgent "
                "was provided to the workflow."
            )

        try:
            result = self.brand_inspection_agent.run(
                image_path=state["image_path"],
                rule_ids=rule_ids,
            )
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SUCCEEDED,
                rule_ids,
                result.check_id,
            )
            return {
                "brand_inspection": result,
                "execution_trace": trace,
            }

        except Exception as exc:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.FAILED,
                rule_ids,
                message=str(exc),
            )
            return {
                "brand_inspection": None,
                "execution_trace": trace,
            }

    def _inspect_medical_visual(
        self,
        state: InspectionWorkflowState,
    ) -> dict[str, Any]:
        agent_name = "medical_visual_inspection"
        rule_ids = self._selected_rule_ids(state["plan"], "HV-MED-")

        if not rule_ids:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SKIPPED,
                message="No medical visual rules were selected.",
            )
            return {
                "medical_visual_inspection": None,
                "execution_trace": trace,
            }

        if self.medical_visual_inspection_agent is None:
            raise RuntimeError(
                "Medical visual rules were selected, but no "
                "MedicalVisualInspectionAgent was provided to the workflow."
            )

        try:
            result = self.medical_visual_inspection_agent.run(
                image_path=state["image_path"],
                rule_ids=rule_ids,
            )
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.SUCCEEDED,
                rule_ids,
                result.check_id,
            )
            return {
                "medical_visual_inspection": result,
                "execution_trace": trace,
            }

        except Exception as exc:
            trace = self._add_execution(
                state,
                agent_name,
                AgentExecutionStatus.FAILED,
                rule_ids,
                message=str(exc),
            )
            return {
                "medical_visual_inspection": None,
                "execution_trace": trace,
            }

    def _build_inspection_report(
        self,
        state: InspectionWorkflowState,
    ) -> dict[str, Any]:
        check_results = [
            result
            for result in (
                state.get("text_inspection"),
                state.get("brand_inspection"),
                state.get("medical_visual_inspection"),
            )
            if result is not None
        ]

        report = self.report_builder.build(
            image_path=state["image_path"],
            plan=state["plan"],
            check_results=check_results,
            execution_trace=state.get("execution_trace", []),
            image_understanding=state.get("image_understanding", {}),
        )

        return {"final_report": report}

    def run(
        self,
        image_path: str,
        context: InspectionContext,
    ) -> InspectionWorkflowState:
        initial_state: InspectionWorkflowState = {
            "image_path": image_path,
            "context": context,
        }
        return self.graph.invoke(initial_state)
