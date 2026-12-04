import sqlite3

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from rxquill.workflows.supervisor import RxQuillSupervisor
from rxquill.core.inspection_plan import InspectionContext


class FakeImageUnderstandingService:
    def __init__(self):
        self.calls = []

    def analyze(self, image_path, question=None):
        self.calls.append({
            "image_path": image_path,
            "question": question,
        })
        return {
            "image_path": image_path,
            "model": "fake-vlm",
            "analysis": {
                "answer": f"Answer to: {question}",
                "status": None,
                "evidence": ["Visible image evidence"],
                "uncertainties": [],
                "requires_human_review": False,
            },
        }


class FakeTextVLMClient:
    def __init__(self):
        self.calls = []
        self.model = "fake-qwen"
        self.response = None

    def converse(self, messages, system_prompt=None, temperature=0.4):
        self.calls.append({
            "messages": messages,
            "system_prompt": system_prompt,
            "temperature": temperature,
        })
        if self.response is not None:
            return self.response
        return f"Text response to: {messages[-1]['content']}"


class FakeApplication:
    def __init__(self):
        self.image_understanding_service = FakeImageUnderstandingService()
        self.vlm_client = FakeTextVLMClient()
        self.generated_calls = []
        self.inspected_calls = []
        self.localization_calls = []
        self.localized_generation_calls = []

    def generate_localized_image(
        self, source_image_path, edit_prompt, seed=None, image_id=None
    ):
        self.localized_generation_calls.append({
            "source_image_path": source_image_path,
            "edit_prompt": edit_prompt,
            "seed": seed,
            "image_id": image_id,
        })
        return {
            "image_path": "/tmp/localized-generated.png",
            "filename": "localized-generated.png",
        }

    def compare_localization(
        self,
        source_image_path,
        target_image_path,
        target_market,
        target_language,
        source_copy=None,
        target_copy=None,
        locked_invariants=None,
    ):
        self.localization_calls.append({
            "source_image_path": source_image_path,
            "target_image_path": target_image_path,
            "target_market": target_market,
            "target_language": target_language,
            "source_copy": source_copy,
            "target_copy": target_copy,
            "locked_invariants": locked_invariants,
        })
        return {
            "status": "NEEDS_HUMAN_REVIEW",
            "requires_human_review": True,
            "summary": "Localization comparison completed.",
        }

    def generate_image(self, prompt, width, height, seed):
        self.generated_calls.append({
            "prompt": prompt,
            "width": width,
            "height": height,
            "seed": seed,
        })
        return {
            "image_path": "/tmp/generated-test.png",
            "filename": "generated-test.png",
        }

    def inspect_image(self, image_path, context):
        self.inspected_calls.append({
            "image_path": image_path,
            "context": context,
        })
        return {"overall_status": "NEEDS_HUMAN_REVIEW"}


@pytest.fixture
def setup_supervisor():
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()

    application = FakeApplication()
    supervisor = RxQuillSupervisor(application, checkpointer)

    yield supervisor, application

    connection.close()


def test_generate_route(setup_supervisor):
    supervisor, application = setup_supervisor
    application.vlm_client.response = (
        "Photorealistic healthcare consultation in a bright modern clinic, "
        "a doctor speaking with an adult patient, natural window lighting."
    )

    result = supervisor.invoke(
        {
            "task": "generate",
            "prompt": "A doctor talking to a patient",
            "width": 1024,
            "height": 768,
            "seed": 42,
        },
        thread_id="generation-test",
    )

    enhanced = (
        "Photorealistic healthcare consultation in a bright modern clinic, "
        "a doctor speaking with an adult patient, natural window lighting."
    )
    assert application.generated_calls == [{
        "prompt": enhanced,
        "width": 1024,
        "height": 768,
        "seed": 42,
    }]
    assert len(application.vlm_client.calls) == 1
    assert application.vlm_client.calls[0]["messages"][0]["content"] == (
        "A doctor talking to a patient"
    )
    assert result["original_prompt"] == "A doctor talking to a patient"
    assert result["enhanced_prompt"] == enhanced
    assert result["generation"]["prompt_enhancement_status"] == "ENHANCED"
    assert result["generation"]["image_path"] == "/tmp/generated-test.png"
    assert result["image_path"] == "/tmp/generated-test.png"
    assert result["execution_trace"][-1]["node"] == "generate"


def test_chat_route_preserves_conversation_context(setup_supervisor):
    supervisor, application = setup_supervisor

    first = supervisor.invoke(
        {
            "task": "chat",
            "image_path": "/tmp/sample.png",
            "question": "What objects are visible?",
        },
        thread_id="chat-test",
    )

    second = supervisor.invoke(
        {
            "task": "chat",
            "question": "Describe the first object.",
        },
        thread_id="chat-test",
    )

    assert len(application.image_understanding_service.calls) == 2

    second_question = application.image_understanding_service.calls[1]["question"]
    assert "What objects are visible?" in second_question
    assert "Answer to: What objects are visible?" in second_question
    assert "Describe the first object." in second_question

    assert len(second["conversation"]) == 4
    assert second["execution_trace"][-1]["node"] == "chat"


def test_chat_state_is_separate_between_threads(setup_supervisor):
    supervisor, application = setup_supervisor

    supervisor.invoke(
        {
            "task": "chat",
            "image_path": "/tmp/sample.png",
            "question": "First thread question",
        },
        thread_id="thread-one",
    )

    supervisor.invoke(
        {
            "task": "chat",
            "image_path": "/tmp/other.png",
            "question": "Second thread question",
        },
        thread_id="thread-two",
    )

    second_question = application.image_understanding_service.calls[1]["question"]
    assert "First thread question" not in second_question


def test_inspect_route(setup_supervisor):
    supervisor, application = setup_supervisor
    context = InspectionContext(market="US", language="en-US")

    result = supervisor.invoke(
        {
            "task": "inspect",
            "image_path": "/tmp/sample.png",
            "context": context,
        },
        thread_id="inspection-test",
    )

    assert application.inspected_calls == [{
        "image_path": "/tmp/sample.png",
        "context": context,
    }]
    assert result["report"]["overall_status"] == "NEEDS_HUMAN_REVIEW"
    assert result["execution_trace"][-1]["node"] == "inspect"


@pytest.mark.parametrize("task", ["", "unknown"])
def test_rejects_unsupported_task(setup_supervisor, task):
    supervisor, _ = setup_supervisor

    with pytest.raises(ValueError, match="Unsupported task"):
        supervisor.invoke(
            {"task": task},
            thread_id="invalid-task-test",
        )


def test_rejects_empty_thread_id(setup_supervisor):
    supervisor, _ = setup_supervisor

    with pytest.raises(ValueError, match="thread_id"):
        supervisor.invoke(
            {"task": "chat"},
            thread_id=" ",
        )


def test_chat_requires_image_and_question(setup_supervisor):
    supervisor, _ = setup_supervisor

    with pytest.raises(ValueError, match="image_path"):
        supervisor.invoke(
            {"task": "chat", "question": "What is visible?"},
            thread_id="missing-image-test",
        )

    with pytest.raises(ValueError, match="question"):
        supervisor.invoke(
            {"task": "chat", "image_path": "/tmp/sample.png", "question": " "},
            thread_id="missing-question-test",
        )


def test_chat_context_survives_sqlite_reopen(tmp_path):
    database_path = tmp_path / "supervisor_checkpoints.sqlite"
    thread_id = "persistent-chat-test"

    # First application instance: save the first conversation turn.
    connection_one = sqlite3.connect(
        str(database_path),
        check_same_thread=False,
    )
    checkpointer_one = SqliteSaver(connection_one)
    checkpointer_one.setup()

    application_one = FakeApplication()
    supervisor_one = RxQuillSupervisor(application_one, checkpointer_one)

    supervisor_one.invoke(
        {
            "task": "chat",
            "image_path": "/tmp/sample.png",
            "question": "What objects are visible?",
        },
        thread_id=thread_id,
    )

    connection_one.close()

    # Second application instance: reopen the same database.
    connection_two = sqlite3.connect(
        str(database_path),
        check_same_thread=False,
    )
    checkpointer_two = SqliteSaver(connection_two)
    checkpointer_two.setup()

    application_two = FakeApplication()
    supervisor_two = RxQuillSupervisor(application_two, checkpointer_two)

    result = supervisor_two.invoke(
        {
            "task": "chat",
            "question": "Describe the first object.",
        },
        thread_id=thread_id,
    )

    restored_question = application_two.image_understanding_service.calls[0]["question"]

    assert "What objects are visible?" in restored_question
    assert "Answer to: What objects are visible?" in restored_question
    assert "Describe the first object." in restored_question
    assert len(result["conversation"]) == 4

    connection_two.close()


def test_localize_route_returns_candidate_without_running_qa(setup_supervisor):
    supervisor, application = setup_supervisor

    result = supervisor.invoke(
        {
            "task": "localize",
            "source_image_path": "/tmp/source.png",
            "target_image_path": "/tmp/target.png",
            "target_market": "DE",
            "target_language": "de-DE",
            "source_copy": "Your care, clearly explained",
            "target_copy": "Ihre Versorgung – klar erklärt",
            "locked_invariants": ["consultation", "medical meaning"],
        },
        thread_id="localization-test",
    )

    assert result["target_image_path"] == "/tmp/target.png"
    assert result["image_path"] == "/tmp/target.png"
    assert result["localization_comparison"]["summary"] == (
        "Localization comparison completed."
    )
    assert len(application.localization_calls) == 1
    assert application.localization_calls[0] == {
        "source_image_path": "/tmp/source.png",
        "target_image_path": "/tmp/target.png",
        "target_market": "DE",
        "target_language": "de-DE",
        "source_copy": "Your care, clearly explained",
        "target_copy": "Ihre Versorgung – klar erklärt",
        "locked_invariants": ["consultation", "medical meaning"],
    }
    assert "report" not in result
    assert application.inspected_calls == []
    assert application.localized_generation_calls == []
    assert result["execution_trace"][-1]["node"] == "localize"


def test_localize_route_generates_candidate_without_running_qa(setup_supervisor):
    supervisor, application = setup_supervisor

    result = supervisor.invoke(
        {
            "task": "localize",
            "source_image_path": "/tmp/source.png",
            "edit_prompt": "Adapt the image for the German market.",
            "target_market": "DE",
            "target_language": "de-DE",
            "seed": 42,
            "localized_image_id": "localized-test",
        },
        thread_id="localization-generation-test",
    )

    assert result["image_path"] == "/tmp/localized-generated.png"
    assert result["target_image_path"] == "/tmp/localized-generated.png"
    assert result["localized_generation"]["filename"] == (
        "localized-generated.png"
    )
    assert application.localized_generation_calls == [{
        "source_image_path": "/tmp/source.png",
        "edit_prompt": "Adapt the image for the German market.",
        "seed": 42,
        "image_id": "localized-test",
    }]
    assert len(application.localization_calls) == 1
    assert application.localization_calls[0] == {
        "source_image_path": "/tmp/source.png",
        "target_image_path": "/tmp/localized-generated.png",
        "target_market": "DE",
        "target_language": "de-DE",
        "source_copy": None,
        "target_copy": None,
        "locked_invariants": None,
    }
    assert result["localization_comparison"]["summary"] == (
        "Localization comparison completed."
    )
    assert application.inspected_calls == []
    assert "report" not in result


def test_localize_route_requires_source_image(setup_supervisor):
    supervisor, application = setup_supervisor

    with pytest.raises(ValueError, match="source_image_path"):
        supervisor.invoke(
            {
                "task": "localize",
                "target_image_path": "/tmp/target.png",
                "target_market": "DE",
                "target_language": "de-DE",
            },
            thread_id="localization-missing-source",
        )

    assert application.localized_generation_calls == []
    assert application.inspected_calls == []


def test_localize_route_requires_target_image_or_edit_prompt(setup_supervisor):
    supervisor, application = setup_supervisor

    with pytest.raises(ValueError, match="target_image_path"):
        supervisor.invoke(
            {
                "task": "localize",
                "source_image_path": "/tmp/source.png",
                "target_market": "DE",
                "target_language": "de-DE",
            },
            thread_id="localization-missing-target",
        )

    assert application.localized_generation_calls == []
    assert application.inspected_calls == []


def test_localize_route_requires_target_market(setup_supervisor):
    supervisor, application = setup_supervisor

    with pytest.raises(ValueError, match="target_market"):
        supervisor.invoke(
            {
                "task": "localize",
                "source_image_path": "/tmp/source.png",
                "target_image_path": "/tmp/target.png",
                "target_language": "de-DE",
            },
            thread_id="localization-missing-market",
        )

    assert application.inspected_calls == []


def test_localize_route_requires_target_language(setup_supervisor):
    supervisor, application = setup_supervisor

    with pytest.raises(ValueError, match="target_language"):
        supervisor.invoke(
            {
                "task": "localize",
                "source_image_path": "/tmp/source.png",
                "target_image_path": "/tmp/target.png",
                "target_market": "DE",
            },
            thread_id="localization-missing-language",
        )

    assert application.inspected_calls == []


def test_localization_image_survives_checkpoint_resume(tmp_path):
    database_path = tmp_path / "localization_checkpoints.sqlite"
    thread_id = "persistent-localization-test"

    connection_one = sqlite3.connect(
        str(database_path),
        check_same_thread=False,
    )
    checkpointer_one = SqliteSaver(connection_one)
    checkpointer_one.setup()

    application_one = FakeApplication()
    supervisor_one = RxQuillSupervisor(application_one, checkpointer_one)

    first_result = supervisor_one.invoke(
        {
            "task": "localize",
            "source_image_path": "/tmp/source.png",
            "target_image_path": "/tmp/target.png",
            "target_market": "DE",
            "target_language": "de-DE",
        },
        thread_id=thread_id,
    )

    assert first_result["image_path"] == "/tmp/target.png"
    assert first_result["localization_comparison"]["summary"] == (
        "Localization comparison completed."
    )
    assert first_result["localization_comparison"]["requires_human_review"] is True
    assert "report" not in first_result
    connection_one.close()

    connection_two = sqlite3.connect(
        str(database_path),
        check_same_thread=False,
    )
    checkpointer_two = SqliteSaver(connection_two)
    checkpointer_two.setup()

    application_two = FakeApplication()
    supervisor_two = RxQuillSupervisor(application_two, checkpointer_two)

    resumed = supervisor_two.invoke(
        {
            "task": "inspect",
            "image_path": "/tmp/another.png",
            "context": InspectionContext(market="US", language="en-US"),
        },
        thread_id=thread_id,
    )

    assert resumed["target_image_path"] == "/tmp/target.png"
    assert resumed["image_path"] == "/tmp/another.png"
    assert resumed["report"]["overall_status"] == "NEEDS_HUMAN_REVIEW"
    assert len(application_two.inspected_calls) == 1
    assert application_two.localization_calls == []

    connection_two.close()


def test_conversation_route_answers_without_an_image(setup_supervisor):
    supervisor, application = setup_supervisor

    result = supervisor.invoke(
        {"task": "conversation", "question": "Hi"},
        thread_id="normal-conversation-test",
    )

    assert result["chat_result"]["answer"] == "Text response to: Hi"
    assert result["chat_result"]["mode"] == "text"
    assert result["chat_result"]["model"] == "fake-qwen"
    assert application.vlm_client.calls[0]["messages"] == [
        {"role": "user", "content": "Hi"}
    ]
    assert application.image_understanding_service.calls == []
    assert application.generated_calls == []
    assert result["execution_trace"][-1]["node"] == "conversation"


def test_conversation_route_preserves_text_history(setup_supervisor):
    supervisor, application = setup_supervisor

    supervisor.invoke(
        {"task": "conversation", "question": "What is RxQuill?"},
        thread_id="text-history-test",
    )

    result = supervisor.invoke(
        {"task": "conversation", "question": "What can it do?"},
        thread_id="text-history-test",
    )

    messages = application.vlm_client.calls[-1]["messages"]
    assert messages[0] == {
        "role": "user",
        "content": "What is RxQuill?",
    }
    assert messages[-1] == {
        "role": "user",
        "content": "What can it do?",
    }
    assert len(result["conversation"]) == 4


def test_conversation_route_rejects_empty_question(setup_supervisor):
    supervisor, _ = setup_supervisor

    with pytest.raises(ValueError, match="question"):
        supervisor.invoke(
            {"task": "conversation", "question": " "},
            thread_id="empty-conversation-test",
        )


def test_conversation_route_does_not_trigger_generation_or_qa(setup_supervisor):
    supervisor, application = setup_supervisor

    supervisor.invoke(
        {
            "task": "conversation",
            "question": "Hi, can you explain the platform?",
        },
        thread_id="no-side-effects-test",
    )

    assert application.generated_calls == []
    assert application.inspected_calls == []
    assert application.image_understanding_service.calls == []
