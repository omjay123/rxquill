"""Shared LangGraph supervisor for RxQuill application workflows."""

from __future__ import annotations

from dataclasses import replace

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from rxquill.agents.image_prompt_enhancement_agent import ImagePromptEnhancementAgent


class SupervisorState(TypedDict, total=False):
    """Shared state carried between supervisor turns for one thread."""

    task: str
    thread_id: str
    prompt: str
    original_prompt: str
    enhanced_prompt: str
    prompt_enhancement: dict[str, Any]
    width: int
    height: int
    seed: int | None
    image_path: str

    # Localization inputs
    source_image_path: str
    target_image_path: str
    target_market: str
    target_language: str
    localized_image_id: str
    edit_prompt: str
    localized_generation: dict[str, Any]
    source_copy: str | None
    target_copy: str | None
    locked_invariants: list[str]
    localization_comparison: dict[str, Any]

    context: Any
    question: str
    conversation: list[dict[str, Any]]
    generation: dict[str, Any]
    chat_result: dict[str, Any]
    report: Any
    execution_trace: list[dict[str, Any]]


class RxQuillSupervisor:
    """Route application requests through one checkpointed LangGraph."""

    SUPPORTED_TASKS = {"generate", "chat", "inspect", "localize", "conversation"}

    def __init__(self, application: Any, checkpointer: Any):
        self.application = application
        self.checkpointer = checkpointer

        self.prompt_enhancement_agent = ImagePromptEnhancementAgent(
            application.vlm_client
        )

        builder = StateGraph(SupervisorState)
        builder.add_node("generate", self._generate)
        builder.add_node("chat", self._chat)
        builder.add_node("conversation", self._conversation)
        builder.add_node("inspect", self._inspect)
        builder.add_node("localize", self._localize)

        builder.add_conditional_edges(START, self._route)
        builder.add_edge("generate", END)
        builder.add_edge("chat", END)
        builder.add_edge("conversation", END)
        builder.add_edge("inspect", END)
        builder.add_edge("localize", END)

        self.graph = builder.compile(checkpointer=checkpointer)

    @classmethod
    def _route(cls, state: SupervisorState) -> str:
        task = state.get("task", "").strip().lower()
        if task not in cls.SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task '{task}'. "
                f"Choose one of: {', '.join(sorted(cls.SUPPORTED_TASKS))}."
            )
        return task

    @staticmethod
    def _append_trace(
        state: SupervisorState,
        task: str,
    ) -> list[dict[str, Any]]:
        trace = list(state.get("execution_trace", []))
        trace.append({"node": task, "status": "SUCCEEDED"})
        return trace

    def _generate(self, state: SupervisorState) -> dict[str, Any]:
        original_prompt = state.get("prompt", "").strip()

        prompt_result = self.prompt_enhancement_agent.enhance(
            original_prompt
        )
        enhanced_prompt = prompt_result["enhanced_prompt"]

        generation = self.application.generate_image(
            prompt=enhanced_prompt,
            width=state.get("width", 1024),
            height=state.get("height", 1024),
            seed=state.get("seed"),
        )

        # Keep prompt provenance alongside the generated image.
        generation = dict(generation)
        generation["original_prompt"] = original_prompt
        generation["enhanced_prompt"] = enhanced_prompt
        generation["prompt_enhancement_status"] = prompt_result["status"]
        generation["prompt_enhancement_model"] = prompt_result["model"]

        if prompt_result.get("warning"):
            generation["prompt_enhancement_warning"] = (
                prompt_result["warning"]
            )

        return {
            "generation": generation,
            "image_path": generation["image_path"],
            "original_prompt": original_prompt,
            "enhanced_prompt": enhanced_prompt,
            "prompt_enhancement": prompt_result,
            "execution_trace": self._append_trace(state, "generate"),
        }

    def _chat(self, state: SupervisorState) -> dict[str, Any]:
        image_path = state.get("image_path", "")
        question = state.get("question", "").strip()

        if not image_path:
            raise ValueError("An image_path is required for image chat.")
        if not question:
            raise ValueError("A non-empty question is required for image chat.")

        conversation = list(state.get("conversation", []))
        recent_context = conversation[-12:]

        context_text = "\n".join(
            f"{'User' if item.get('role') == 'user' else 'Assistant'}: "
            f"{item.get('content', item.get('answer', ''))}"
            for item in recent_context
        )

        contextual_question = question
        if context_text:
            contextual_question = (
                "Use this recent conversation as context, but re-check the "
                "supplied image before answering.\n\n"
                f"Conversation:\n{context_text}\n\n"
                f"Current question: {question}"
            )

        result = self.application.image_understanding_service.analyze(
            image_path=image_path,
            question=contextual_question,
        )

        analysis = result["analysis"]
        answer = analysis.get("answer", "")

        conversation.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer, "answer": answer},
        ])

        return {
            "chat_result": result,
            "conversation": conversation[-24:],
            "execution_trace": self._append_trace(state, "chat"),
        }

    def _conversation(self, state: SupervisorState) -> dict[str, Any]:
        """Handle ordinary text conversation without requiring an image."""

        question = state.get("question", "").strip()
        if not question:
            raise ValueError("A non-empty question is required for conversation.")

        history = list(state.get("conversation", []))[-12:]
        messages = []

        for item in history:
            role = item.get("role")
            content = item.get("content", item.get("answer", ""))

            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": str(content)})

        if not (
            messages
            and messages[-1]["role"] == "user"
            and messages[-1]["content"].strip() == question
        ):
            messages.append({"role": "user", "content": question})

        system_prompt = """
You are HealthVision AI, the conversational assistant for RxQuill.

RxQuill is a healthcare image-generation and visual-assurance platform.
It supports healthcare image generation, image understanding, optional
pre-review visual QA, image localization, and human review handoff.

Rules:
- Answer greetings and ordinary questions naturally.
- Explain RxQuill clearly when asked about the application.
- Do not claim an image was generated, inspected, or localized unless
  the corresponding workflow actually ran.
- Never trigger generation, QA, or localization from ordinary chat.
- Explain available workflows when users ask how to perform an action.
- Never claim automated QA replaces medical, legal, or regulatory reviewers.
- Do not invent application features, test results, or regulatory approvals.
- Keep answers clear and concise.
"""

        answer = self.application.vlm_client.converse(
            messages=messages,
            system_prompt=system_prompt,
        )

        conversation = messages + [
            {"role": "assistant", "content": answer, "answer": answer}
        ]

        return {
            "chat_result": {
                "answer": answer,
                "model": self.application.vlm_client.model,
                "mode": "text",
            },
            "conversation": conversation[-24:],
            "execution_trace": self._append_trace(state, "conversation"),
        }

    def _inspect(self, state: SupervisorState) -> dict[str, Any]:
        image_path = state.get("image_path", "")
        context = state.get("context")

        if not image_path:
            raise ValueError("An image_path is required for inspection.")
        if context is None:
            raise ValueError("An InspectionContext is required for inspection.")

        report = self.application.inspect_image(
            image_path=image_path,
            context=context,
        )

        return {
            "report": report,
            "execution_trace": self._append_trace(state, "inspect"),
        }

    def _localize(self, state: SupervisorState) -> dict[str, Any]:
        """Generate or accept a localized candidate without running QA."""

        source_image_path = state.get("source_image_path", "")
        target_image_path = state.get("target_image_path", "")
        edit_prompt = state.get("edit_prompt", "")

        if not source_image_path:
            raise ValueError("A source_image_path is required for localization.")

        # Market and language describe the localization target, not QA context.
        # The context fallback temporarily supports the existing Streamlit UI.
        context = state.get("context")
        target_market = state.get("target_market") or getattr(
            context, "market", None
        )
        target_language = state.get("target_language") or getattr(
            context, "language", None
        )

        if not target_market:
            raise ValueError("A target_market is required for localization.")
        if not target_language:
            raise ValueError("A target_language is required for localization.")

        localized_generation = None

        # An existing candidate can be supplied, or generated from the source.
        if not target_image_path:
            if not edit_prompt or not edit_prompt.strip():
                raise ValueError(
                    "Provide either a target_image_path or an edit_prompt "
                    "to generate a localized candidate."
                )

            localized_generation = self.application.generate_localized_image(
                source_image_path=source_image_path,
                edit_prompt=edit_prompt,
                seed=state.get("seed"),
                image_id=state.get("localized_image_id"),
            )
            target_image_path = localized_generation["image_path"]

        localization_comparison = self.application.compare_localization(
            source_image_path=source_image_path,
            target_image_path=target_image_path,
            target_market=target_market,
            target_language=target_language,
            source_copy=state.get("source_copy"),
            target_copy=state.get("target_copy"),
            locked_invariants=state.get("locked_invariants"),
        )

        result = {
            "target_image_path": target_image_path,
            "image_path": target_image_path,
            "localization_comparison": localization_comparison,
            "execution_trace": self._append_trace(state, "localize"),
        }

        if localized_generation is not None:
            result["localized_generation"] = localized_generation

        return result

    def invoke(
        self,
        payload: dict[str, Any],
        thread_id: str,
    ) -> SupervisorState:
        """Execute one task and checkpoint its state under thread_id."""
        if not thread_id or not thread_id.strip():
            raise ValueError("A non-empty thread_id is required.")

        task = str(payload.get("task", "")).strip().lower()
        if task not in self.SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported task '{task}'. "
                f"Choose one of: {', '.join(sorted(self.SUPPORTED_TASKS))}."
            )

        config = {"configurable": {"thread_id": thread_id}}
        return self.graph.invoke(
            {**payload, "task": task, "thread_id": thread_id},
            config=config,
        )
