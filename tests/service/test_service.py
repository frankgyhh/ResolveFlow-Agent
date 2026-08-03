import json
from unittest.mock import AsyncMock, Mock, patch

import langsmith
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.types import Command, Interrupt, StateSnapshot

from agents.agents import Agent
from schema import ChatHistory, ChatMessage, ServiceMetadata
from schema.models import AnthropicModelName, OpenAIModelName


def test_invoke(test_client, mock_agent) -> None:
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is 70 degrees."
    mock_agent.ainvoke.return_value = [("values", {"messages": [AIMessage(content=ANSWER)]})]

    response = test_client.post("/invoke", json={"message": QUESTION})
    assert response.status_code == 200

    mock_agent.ainvoke.assert_awaited_once()
    input_message = mock_agent.ainvoke.await_args.kwargs["input"]["messages"][0]
    assert input_message.content == QUESTION

    output = ChatMessage.model_validate(response.json())
    assert output.type == "ai"
    assert output.content == ANSWER


def test_invoke_custom_agent(test_client, mock_agent) -> None:
    """Test that /invoke works with a custom agent_id path parameter."""
    CUSTOM_AGENT = "custom_agent"
    QUESTION = "What is the weather in Tokyo?"
    CUSTOM_ANSWER = "The weather in Tokyo is sunny."
    DEFAULT_ANSWER = "This is from the default agent."

    # Create a separate mock for the default agent
    default_mock = AsyncMock()
    default_mock.ainvoke.return_value = [
        ("values", {"messages": [AIMessage(content=DEFAULT_ANSWER)]})
    ]

    # Configure our custom mock agent
    mock_agent.ainvoke.return_value = [("values", {"messages": [AIMessage(content=CUSTOM_ANSWER)]})]

    # Patch get_agent to return the correct agent based on the provided agent_id
    def agent_lookup(agent_id):
        if agent_id == CUSTOM_AGENT:
            return mock_agent
        return default_mock

    with patch("service.service.get_agent", side_effect=agent_lookup):
        response = test_client.post(f"/{CUSTOM_AGENT}/invoke", json={"message": QUESTION})
        assert response.status_code == 200

        # Verify custom agent was called and default wasn't
        mock_agent.ainvoke.assert_awaited_once()
        default_mock.ainvoke.assert_not_awaited()

        input_message = mock_agent.ainvoke.await_args.kwargs["input"]["messages"][0]
        assert input_message.content == QUESTION

        output = ChatMessage.model_validate(response.json())
        assert output.type == "ai"
        assert output.content == CUSTOM_ANSWER  # Verify we got the custom agent's response


def test_invoke_model_param(test_client, mock_agent) -> None:
    """Test that the model parameter is correctly passed to the agent if specified."""
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is sunny."
    CUSTOM_MODEL = OpenAIModelName.GPT_5_MINI
    mock_agent.ainvoke.return_value = [("values", {"messages": [AIMessage(content=ANSWER)]})]

    response = test_client.post("/invoke", json={"message": QUESTION, "model": CUSTOM_MODEL})
    assert response.status_code == 200

    # Verify the model was passed correctly in the config
    mock_agent.ainvoke.assert_awaited_once()
    config = mock_agent.ainvoke.await_args.kwargs["config"]
    assert config["configurable"]["model"] == CUSTOM_MODEL

    # Verify the response is still correct
    output = ChatMessage.model_validate(response.json())
    assert output.type == "ai"
    assert output.content == ANSWER

    # Verify a valid enum outside the configured allowlist returns a 400.
    unavailable_model = AnthropicModelName.SONNET_45
    response = test_client.post("/invoke", json={"message": QUESTION, "model": unavailable_model})
    assert response.status_code == 400
    assert "not available" in response.json()["detail"]

    # Verify a malformed model string still fails request validation.
    INVALID_MODEL = "gpt-7-notreal"
    response = test_client.post("/invoke", json={"message": QUESTION, "model": INVALID_MODEL})
    assert response.status_code == 422


def test_invoke_no_model_param_uses_none_default(test_client, mock_agent) -> None:
    """Test that when no model is specified, UserInput defaults to None and isn't passed to the runnable config (not hardcoded gpt-5-nano)."""
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is sunny."
    mock_agent.ainvoke.return_value = [("values", {"messages": [AIMessage(content=ANSWER)]})]

    # Don't specify model in the request
    response = test_client.post("/invoke", json={"message": QUESTION})
    assert response.status_code == 200

    mock_agent.ainvoke.assert_awaited_once()
    config = mock_agent.ainvoke.await_args.kwargs["config"]
    assert "model" not in config["configurable"]  # Should not be present when None

    # Verify the response is still correct
    output = ChatMessage.model_validate(response.json())
    assert output.type == "ai"
    assert output.content == ANSWER


def test_invoke_custom_agent_config(test_client, mock_agent) -> None:
    """Test that the agent_config parameter is correctly passed to the agent."""
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is sunny."
    CUSTOM_CONFIG = {"spicy_level": 0.1, "additional_param": "value_foo"}

    mock_agent.ainvoke.return_value = [("values", {"messages": [AIMessage(content=ANSWER)]})]

    response = test_client.post(
        "/invoke", json={"message": QUESTION, "agent_config": CUSTOM_CONFIG}
    )
    assert response.status_code == 200

    # Verify the agent_config was passed correctly in the config
    mock_agent.ainvoke.assert_awaited_once()
    config = mock_agent.ainvoke.await_args.kwargs["config"]
    assert config["configurable"]["spicy_level"] == 0.1
    assert config["configurable"]["additional_param"] == "value_foo"

    # Verify the response is still correct
    output = ChatMessage.model_validate(response.json())
    assert output.type == "ai"
    assert output.content == ANSWER

    # Verify a reserved key in agent_config throws a validation error
    INVALID_CONFIG = {"model": "gpt-5-nano"}
    response = test_client.post(
        "/invoke", json={"message": QUESTION, "agent_config": INVALID_CONFIG}
    )
    assert response.status_code == 422


def test_invoke_interrupt(test_client, mock_agent) -> None:
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is 70 degrees."
    INTERRUPT = "Confirm weather check"
    mock_agent.ainvoke.return_value = [
        ("values", {"messages": [AIMessage(content=ANSWER)]}),
        ("updates", {"__interrupt__": [Interrupt(value=INTERRUPT)]}),
    ]

    response = test_client.post("/invoke", json={"message": QUESTION})
    assert response.status_code == 200

    mock_agent.ainvoke.assert_awaited_once()
    input_message = mock_agent.ainvoke.await_args.kwargs["input"]["messages"][0]
    assert input_message.content == QUESTION

    output = ChatMessage.model_validate(response.json())
    assert output.type == "ai"
    assert output.content == INTERRUPT
    assert output.interrupt == INTERRUPT


def test_invoke_returns_structured_refund_interrupt(test_client, mock_agent) -> None:
    interrupt_value = {
        "type": "refund_approval",
        "approval_id": "approval-1",
        "action_id": "action-1",
        "reason": "Refund requires review",
    }
    mock_agent.ainvoke.return_value = [
        ("values", {"messages": [AIMessage(content="Refund queued for review")]}),
        ("updates", {"__interrupt__": [Interrupt(value=interrupt_value)]}),
        ("values", {"messages": [AIMessage(content="Refund queued for review")]}),
    ]

    response = test_client.post("/invoke", json={"message": "Refund the duplicate charge"})

    assert response.status_code == 200
    output = ChatMessage.model_validate(response.json())
    assert output.interrupt == interrupt_value
    assert "批准或拒绝" in output.content


def test_invoke_resumes_interrupt_with_structured_response(test_client, mock_agent) -> None:
    decision = {
        "approved": True,
        "reviewer_id": "reviewer-1",
        "note": "Validated order and payment evidence",
    }
    mock_agent.aget_state.return_value = Mock(
        tasks=[Mock(interrupts=[Interrupt(value={"type": "refund_approval"})])]
    )

    response = test_client.post(
        "/interrupt-agent/invoke",
        json={
            "message": "Approve refund",
            "interrupt_response": decision,
        },
    )

    assert response.status_code == 200
    command = mock_agent.ainvoke.await_args.kwargs["input"]
    assert isinstance(command, Command)
    assert command.resume == decision


def test_resolveflow_generic_invoke_cannot_resume_approval(test_client, mock_agent) -> None:
    mock_agent.aget_state.return_value = Mock(
        tasks=[Mock(interrupts=[Interrupt(value={"type": "refund_approval"})])]
    )

    response = test_client.post(
        "/resolveflow-agent/invoke",
        json={
            "message": "Approve refund",
            "interrupt_response": {
                "approved": True,
                "reviewer_id": "demo-reviewer",
            },
        },
    )

    assert response.status_code == 403
    assert "reviewer workspace" in response.json()["detail"]
    mock_agent.ainvoke.assert_not_awaited()


def test_reviewer_approval_endpoint_resumes_without_human_message(
    test_client, mock_agent
) -> None:
    pending = {
        "type": "refund_approval",
        "approval_id": "approval-1",
        "action_id": "action-1",
    }
    mock_agent.aget_state.return_value = Mock(
        tasks=[Mock(interrupts=[Interrupt(value=pending)])]
    )
    gateway = Mock()
    gateway.get_ticket_by_id = AsyncMock(
        return_value={
            "ticket_id": "ticket-1",
            "thread_id": "thread-1",
            "customer_id": "demo-customer",
            "status": "waiting_approval",
            "order_id": "order-demo-2001",
            "subject": "Duplicate charge",
        }
    )

    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.post(
            "/resolveflow/tickets/ticket-1/approval",
            json={
                "approved": True,
                "reviewer_id": "demo-reviewer",
                "reviewer_role": "reviewer",
                "note": "Payment records verified",
            },
        )

    assert response.status_code == 200
    command = mock_agent.ainvoke.await_args.kwargs["input"]
    assert isinstance(command, Command)
    assert command.resume == {
        "approved": True,
        "reviewer_id": "demo-reviewer",
        "note": "Payment records verified",
    }


def test_requester_cannot_approve_own_refund(test_client, mock_agent) -> None:
    gateway = Mock()
    gateway.get_ticket_by_id = AsyncMock(
        return_value={
            "ticket_id": "ticket-1",
            "thread_id": "thread-1",
            "customer_id": "demo-customer",
            "status": "waiting_approval",
            "order_id": "order-demo-2001",
            "subject": "Duplicate charge",
        }
    )

    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.post(
            "/resolveflow/tickets/ticket-1/approval",
            json={
                "approved": True,
                "reviewer_id": "demo-customer",
                "reviewer_role": "reviewer",
            },
        )

    assert response.status_code == 403
    mock_agent.ainvoke.assert_not_awaited()


@patch("service.service.LangsmithClient")
def test_feedback(mock_client: langsmith.Client, test_client) -> None:
    ls_instance = mock_client.return_value
    ls_instance.create_feedback.return_value = None
    body = {
        "run_id": "847c6285-8fc9-4560-a83f-4e6285809254",
        "key": "human-feedback-stars",
        "score": 0.8,
    }
    response = test_client.post("/feedback", json=body)
    assert response.status_code == 200
    assert response.json() == {"status": "success"}
    ls_instance.create_feedback.assert_called_once_with(
        run_id="847c6285-8fc9-4560-a83f-4e6285809254",
        key="human-feedback-stars",
        score=0.8,
    )


def test_history(test_client, mock_agent) -> None:
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is 70 degrees."
    user_question = HumanMessage(content=QUESTION)
    agent_response = AIMessage(content=ANSWER)
    mock_agent.aget_state.return_value = StateSnapshot(
        values={"messages": [user_question, agent_response]},
        next=(),
        config={},
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=(),
        interrupts=(),
    )

    response = test_client.post(
        "/history", json={"thread_id": "7bcc7cc1-99d7-4b1d-bdb5-e6f90ed44de6"}
    )
    assert response.status_code == 200

    output = ChatHistory.model_validate(response.json())
    assert output.messages[0].type == "human"
    assert output.messages[0].content == QUESTION
    assert output.messages[1].type == "ai"
    assert output.messages[1].content == ANSWER
    assert output.pending_interrupt is None


def test_history_returns_pending_interrupt(test_client, mock_agent) -> None:
    interrupt_value = {
        "type": "refund_approval",
        "approval_id": "approval-1",
        "action_id": "action-1",
    }
    mock_agent.aget_state.return_value = Mock(
        values={"messages": [HumanMessage(content="Refund the duplicate charge")]},
        tasks=[Mock(interrupts=[Interrupt(value=interrupt_value)])],
    )

    response = test_client.post("/history", json={"thread_id": "refund-thread"})

    assert response.status_code == 200
    output = ChatHistory.model_validate(response.json())
    assert output.pending_interrupt == interrupt_value


def test_history_custom_agent(test_client) -> None:
    """Test that /{agent_id}/history reads the thread through the requested agent's graph."""
    CUSTOM_AGENT = "custom_agent"
    QUESTION = "What is the weather in Tokyo?"
    ANSWER = "The weather in Tokyo is 70 degrees."

    custom_snapshot = StateSnapshot(
        values={"messages": [HumanMessage(content=QUESTION), AIMessage(content=ANSWER)]},
        next=(),
        config={},
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=(),
        interrupts=(),
    )
    # The default agent's graph doesn't know about this thread, so it returns no messages.
    default_snapshot = StateSnapshot(
        values={"messages": []},
        next=(),
        config={},
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=(),
        interrupts=(),
    )

    custom_mock = AsyncMock()
    custom_mock.aget_state.return_value = custom_snapshot
    default_mock = AsyncMock()
    default_mock.aget_state.return_value = default_snapshot

    def agent_lookup(agent_id):
        if agent_id == CUSTOM_AGENT:
            return custom_mock
        return default_mock

    with patch("service.service.get_agent", side_effect=agent_lookup):
        response = test_client.post(
            f"/{CUSTOM_AGENT}/history",
            json={"thread_id": "7bcc7cc1-99d7-4b1d-bdb5-e6f90ed44de6"},
        )
    assert response.status_code == 200

    # The custom agent's graph was used, not the default one.
    custom_mock.aget_state.assert_awaited_once()
    default_mock.aget_state.assert_not_awaited()

    output = ChatHistory.model_validate(response.json())
    assert output.messages[0].type == "human"
    assert output.messages[0].content == QUESTION
    assert output.messages[1].type == "ai"
    assert output.messages[1].content == ANSWER


def test_resolveflow_ticket_detail_endpoint(test_client) -> None:
    gateway = Mock()
    gateway.get_ticket_by_thread = AsyncMock(
        return_value={
            "ticket_id": "ticket-1",
            "thread_id": "thread-1",
            "customer_id": "customer-1",
            "subject": "Duplicate charge",
            "category": "refund",
            "priority": "normal",
            "status": "waiting_approval",
            "assignee_team": "billing-ops",
            "sla_due_at": "2026-07-31T14:00:00Z",
            "escalation_level": 0,
            "created_at": "2026-07-31T10:00:00Z",
            "updated_at": "2026-07-31T10:05:00Z",
            "events": [],
        }
    )
    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.get("/resolveflow/threads/thread-1/ticket")

    assert response.status_code == 200
    assert response.json()["assignee_team"] == "billing-ops"


def test_resolveflow_sla_sweep_endpoint(test_client) -> None:
    gateway = Mock()
    gateway.sweep_overdue_tickets = AsyncMock(
        return_value={"escalated_count": 1, "ticket_ids": ["ticket-overdue"]}
    )
    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.post("/resolveflow/sla/sweep")

    assert response.status_code == 200
    assert response.json() == {
        "escalated_count": 1,
        "ticket_ids": ["ticket-overdue"],
    }


def test_resolveflow_ticket_queue_endpoint(test_client) -> None:
    gateway = Mock()
    gateway.list_tickets = AsyncMock(
        return_value={
            "items": [
                {
                    "ticket_id": "ticket-1",
                    "thread_id": "thread-1",
                    "subject": "Duplicate charge",
                    "category": "refund",
                    "priority": "high",
                    "status": "waiting_approval",
                    "assignee_team": "billing-ops",
                    "sla_due_at": "2026-07-31T14:00:00Z",
                    "escalation_level": 0,
                    "updated_at": "2026-07-31T10:05:00Z",
                }
            ],
            "total": 1,
            "limit": 20,
            "offset": 0,
        }
    )
    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.get(
            "/resolveflow/tickets",
            params={
                "status": "waiting_approval",
                "assignee_team": "billing-ops",
                "priority": "high",
                "overdue": "true",
                "limit": 20,
            },
        )

    assert response.status_code == 200
    assert response.json()["items"][0]["ticket_id"] == "ticket-1"
    gateway.list_tickets.assert_awaited_once_with(
        status="waiting_approval",
        assignee_team="billing-ops",
        priority="high",
        overdue=True,
        limit=20,
        offset=0,
    )


def test_resolveflow_operations_overview_endpoint(test_client) -> None:
    gateway = Mock()
    gateway.operations_overview = AsyncMock(
        return_value={
            "total_open": 2,
            "overdue_count": 1,
            "teams": [
                {"assignee_team": "support-leads", "open_count": 2, "overdue_count": 1}
            ],
        }
    )
    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.get("/resolveflow/operations/overview")

    assert response.status_code == 200
    assert response.json()["overdue_count"] == 1
    assert response.json()["teams"][0]["assignee_team"] == "support-leads"


def test_resolveflow_reassign_ticket_endpoint(test_client) -> None:
    gateway = Mock()
    gateway.reassign_ticket = AsyncMock(
        return_value={
            "ticket_id": "ticket-1",
            "thread_id": "thread-1",
            "subject": "Duplicate charge",
            "category": "refund",
            "priority": "high",
            "status": "in_progress",
            "assignee_team": "support-leads",
            "sla_due_at": "2026-07-31T14:00:00Z",
            "escalation_level": 1,
            "updated_at": "2026-07-31T10:05:00Z",
        }
    )
    payload = {
        "assignee_team": "support-leads",
        "reviewer_id": "operator-1",
        "note": "manual escalation",
    }
    with patch("service.service.get_business_gateway", return_value=gateway):
        response = test_client.post(
            "/resolveflow/tickets/ticket-1/reassign", json=payload
        )

    assert response.status_code == 200
    assert response.json()["assignee_team"] == "support-leads"
    gateway.reassign_ticket.assert_awaited_once_with(
        "ticket-1", "support-leads", "operator-1", "manual escalation"
    )

@pytest.mark.asyncio
async def test_stream(test_client, mock_agent) -> None:
    """Test streaming tokens and messages."""
    QUESTION = "What is the weather in Tokyo?"
    TOKENS = ["The", " weather", " in", " Tokyo", " is", " sunny", "."]
    FINAL_ANSWER = "The weather in Tokyo is sunny."

    # Configure mock to use our async iterator function
    events = [
        (
            "messages",
            (
                AIMessageChunk(content=token),
                {"tags": []},
            ),
        )
        for token in TOKENS
    ] + [
        (
            "updates",
            {"chat_model": {"messages": [AIMessage(content=FINAL_ANSWER)]}},
        )
    ]

    async def mock_astream(**kwargs):
        for event in events:
            yield event

    mock_agent.astream = mock_astream

    # Make request with streaming
    with test_client.stream(
        "POST", "/stream", json={"message": QUESTION, "stream_tokens": True}
    ) as response:
        assert response.status_code == 200

        # Collect all SSE messages
        messages = []
        for line in response.iter_lines():
            if line and line.strip() != "data: [DONE]":  # Skip [DONE] message
                messages.append(json.loads(line.lstrip("data: ")))

        # Verify streamed tokens
        token_messages = [msg for msg in messages if msg["type"] == "token"]
        assert len(token_messages) == len(TOKENS)
        for i, msg in enumerate(token_messages):
            assert msg["content"] == TOKENS[i]

        # Verify final message
        final_messages = [msg for msg in messages if msg["type"] == "message"]
        assert len(final_messages) == 1
        assert final_messages[0]["content"]["content"] == FINAL_ANSWER
        assert final_messages[0]["content"]["type"] == "ai"


@pytest.mark.asyncio
async def test_stream_no_tokens(test_client, mock_agent) -> None:
    """Test streaming without tokens."""
    QUESTION = "What is the weather in Tokyo?"
    TOKENS = ["The", " weather", " in", " Tokyo", " is", " sunny", "."]
    FINAL_ANSWER = "The weather in Tokyo is sunny."

    # Configure mock to use our async iterator function
    events = [
        (
            "messages",
            (
                AIMessageChunk(content=token),
                {"tags": []},
            ),
        )
        for token in TOKENS
    ] + [
        (
            "updates",
            {"chat_model": {"messages": [AIMessage(content=FINAL_ANSWER)]}},
        )
    ]

    async def mock_astream(**kwargs):
        for event in events:
            yield event

    mock_agent.astream = mock_astream

    # Make request with streaming disabled
    with test_client.stream(
        "POST", "/stream", json={"message": QUESTION, "stream_tokens": False}
    ) as response:
        assert response.status_code == 200

        # Collect all SSE messages
        messages = []
        for line in response.iter_lines():
            if line and line.strip() != "data: [DONE]":  # Skip [DONE] message
                messages.append(json.loads(line.lstrip("data: ")))

        # Verify no token messages
        token_messages = [msg for msg in messages if msg["type"] == "token"]
        assert len(token_messages) == 0

        # Verify final message
        assert len(messages) == 1
        assert messages[0]["type"] == "message"
        assert messages[0]["content"]["content"] == FINAL_ANSWER
        assert messages[0]["content"]["type"] == "ai"


def test_stream_interrupt(test_client, mock_agent) -> None:
    QUESTION = "What is the weather in Tokyo?"
    INTERRUPT = "Confirm weather check"
    # Configure mock to use our async iterator function
    events = [
        (
            "updates",
            {"__interrupt__": [Interrupt(value=INTERRUPT)]},
        )
    ]

    async def mock_astream(**kwargs):
        for event in events:
            yield event

    mock_agent.astream = mock_astream

    # Make request with streaming disabled
    with test_client.stream(
        "POST", "/stream", json={"message": QUESTION, "stream_tokens": False}
    ) as response:
        assert response.status_code == 200

        # Collect all SSE messages
        messages = []
        for line in response.iter_lines():
            if line and line.strip() != "data: [DONE]":  # Skip [DONE] message
                messages.append(json.loads(line.lstrip("data: ")))

        # Verify interrupt message
    assert len(messages) == 1
    assert messages[0]["content"]["content"] == INTERRUPT
    assert messages[0]["content"]["type"] == "ai"
    assert messages[0]["content"]["interrupt"] == INTERRUPT


def test_info(test_client, mock_settings) -> None:
    """Test that /info returns the correct service metadata."""

    base_agent = Agent(description="A base agent.", graph_like=None)
    mock_settings.AUTH_SECRET = None
    mock_settings.DEFAULT_MODEL = OpenAIModelName.GPT_5_NANO
    mock_settings.AVAILABLE_MODELS = {OpenAIModelName.GPT_5_NANO, OpenAIModelName.GPT_5_MINI}
    with patch.dict("agents.agents.agents", {"base-agent": base_agent}, clear=True):
        response = test_client.get("/info")
        assert response.status_code == 200
        output = ServiceMetadata.model_validate(response.json())

    assert output.default_agent == "resolveflow-agent"
    assert len(output.agents) == 1
    assert output.agents[0].key == "base-agent"
    assert output.agents[0].description == "A base agent."

    assert output.default_model == OpenAIModelName.GPT_5_NANO
    assert output.models == [OpenAIModelName.GPT_5_MINI, OpenAIModelName.GPT_5_NANO]
