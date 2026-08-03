import json
import os
from unittest.mock import AsyncMock, Mock, patch

import pytest
from httpx import Request, Response

from client import AgentClient, AgentClientError
from schema import AgentInfo, ChatHistory, ChatMessage, ServiceMetadata
from schema.models import OpenAIModelName


def test_init(mock_env):
    """Test client initialization with different parameters."""
    # Test default values
    client = AgentClient(get_info=False)
    assert client.base_url == "http://0.0.0.0"
    assert client.timeout is None

    # Test custom values
    client = AgentClient(
        base_url="http://test",
        timeout=30.0,
        get_info=False,
    )
    assert client.base_url == "http://test"
    assert client.timeout == 30.0
    client.update_agent("test-agent", verify=False)
    assert client.agent == "test-agent"


def test_headers(mock_env):
    """Test header generation with and without auth."""
    # Test without auth
    client = AgentClient(get_info=False)
    assert client._headers == {}

    # Test with auth
    with patch.dict(os.environ, {"AUTH_SECRET": "test-secret"}, clear=True):
        client = AgentClient(get_info=False)
        assert client._headers == {"Authorization": "Bearer test-secret"}


def test_invoke(agent_client):
    """Test synchronous invocation."""
    QUESTION = "What is the weather?"
    ANSWER = "The weather is sunny."

    # Mock successful response
    mock_request = Request("POST", "http://test/invoke")
    mock_response = Response(
        200,
        json={"type": "ai", "content": ANSWER},
        request=mock_request,
    )
    with patch("httpx.post", return_value=mock_response):
        response = agent_client.invoke(QUESTION)
        assert isinstance(response, ChatMessage)
        assert response.type == "ai"
        assert response.content == ANSWER

    # Test with model and thread_id
    with patch("httpx.post", return_value=mock_response) as mock_post:
        response = agent_client.invoke(
            QUESTION,
            model="gpt-5-nano",
            thread_id="test-thread",
        )
        assert isinstance(response, ChatMessage)
        # Verify request
        args, kwargs = mock_post.call_args
        assert kwargs["json"]["message"] == QUESTION
        assert kwargs["json"]["model"] == "gpt-5-nano"
        assert kwargs["json"]["thread_id"] == "test-thread"

    # Test error response
    error_response = Response(500, text="Internal Server Error", request=mock_request)
    with patch("httpx.post", return_value=error_response):
        with pytest.raises(AgentClientError) as exc:
            agent_client.invoke(QUESTION)
        assert "500 Internal Server Error" in str(exc.value)


@pytest.mark.asyncio
async def test_ainvoke(agent_client):
    """Test asynchronous invocation."""
    QUESTION = "What is the weather?"
    ANSWER = "The weather is sunny."

    # Test successful response
    mock_request = Request("POST", "http://test/invoke")
    mock_response = Response(200, json={"type": "ai", "content": ANSWER}, request=mock_request)
    with patch("httpx.AsyncClient.post", return_value=mock_response):
        response = await agent_client.ainvoke(QUESTION)
        assert isinstance(response, ChatMessage)
        assert response.type == "ai"
        assert response.content == ANSWER

    # Test with model and thread_id
    with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
        response = await agent_client.ainvoke(
            QUESTION,
            model="gpt-5-nano",
            thread_id="test-thread",
        )
        assert isinstance(response, ChatMessage)
        assert response.type == "ai"
        assert response.content == ANSWER
        # Verify request
        args, kwargs = mock_post.call_args
        assert kwargs["json"]["message"] == QUESTION
        assert kwargs["json"]["model"] == "gpt-5-nano"
        assert kwargs["json"]["thread_id"] == "test-thread"

    # Test error response
    error_response = Response(500, text="Internal Server Error", request=mock_request)
    with patch("httpx.AsyncClient.post", return_value=error_response):
        with pytest.raises(AgentClientError) as exc:
            await agent_client.ainvoke(QUESTION)
        assert "500 Internal Server Error" in str(exc.value)


def test_stream(agent_client):
    """Test synchronous streaming."""
    QUESTION = "What is the weather?"
    TOKENS = ["The", " weather", " is", " sunny", "."]
    FINAL_ANSWER = "The weather is sunny."

    # Create mock response with streaming events
    events = (
        [f"data: {json.dumps({'type': 'token', 'content': token})}" for token in TOKENS]
        + [
            f"data: {json.dumps({'type': 'message', 'content': {'type': 'ai', 'content': FINAL_ANSWER}})}"
        ]
        + ["data: [DONE]"]
    )

    # Mock the streaming response
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.iter_lines.return_value = events
    mock_response.request = Request("POST", "http://test/stream")
    mock_response.__enter__ = Mock(return_value=mock_response)
    mock_response.__exit__ = Mock(return_value=None)

    with patch("httpx.stream", return_value=mock_response):
        # Collect all streamed responses
        responses = list(agent_client.stream(QUESTION))

        # Verify tokens were streamed
        assert len(responses) == len(TOKENS) + 1  # tokens + final message
        for i, token in enumerate(TOKENS):
            assert responses[i] == token

        # Verify final message
        final_message = responses[-1]
        assert isinstance(final_message, ChatMessage)
        assert final_message.type == "ai"
        assert final_message.content == FINAL_ANSWER

    # Test error response
    error_response = Response(
        500, text="Internal Server Error", request=Request("POST", "http://test/stream")
    )
    error_response_mock = Mock()
    error_response_mock.__enter__ = Mock(return_value=error_response)
    error_response_mock.__exit__ = Mock(return_value=None)
    with patch("httpx.stream", return_value=error_response_mock):
        with pytest.raises(AgentClientError) as exc:
            list(agent_client.stream(QUESTION))
        assert "500 Internal Server Error" in str(exc.value)


@pytest.mark.asyncio
async def test_astream(agent_client):
    """Test asynchronous streaming."""
    QUESTION = "What is the weather?"
    TOKENS = ["The", " weather", " is", " sunny", "."]
    FINAL_ANSWER = "The weather is sunny."

    # Create mock response with streaming events
    events = (
        [f"data: {json.dumps({'type': 'token', 'content': token})}" for token in TOKENS]
        + [
            f"data: {json.dumps({'type': 'message', 'content': {'type': 'ai', 'content': FINAL_ANSWER}})}"
        ]
        + ["data: [DONE]"]
    )

    # Create an async iterator for the events
    async def async_events():
        for event in events:
            yield event

    # Mock the streaming response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.request = Request("POST", "http://test/stream")
    mock_response.raise_for_status = Mock()
    mock_response.aiter_lines = Mock(return_value=async_events())
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.stream = Mock(return_value=mock_response)

    with patch("httpx.AsyncClient", return_value=mock_client):
        # Collect all streamed responses
        responses = []
        async for response in agent_client.astream(QUESTION):
            responses.append(response)

        # Verify tokens were streamed
        assert len(responses) == len(TOKENS) + 1  # tokens + final message
        for i, token in enumerate(TOKENS):
            assert responses[i] == token

        # Verify final message
        final_message = responses[-1]
        assert isinstance(final_message, ChatMessage)
        assert final_message.type == "ai"
        assert final_message.content == FINAL_ANSWER

    # Test error response
    error_response = Response(
        500, text="Internal Server Error", request=Request("POST", "http://test/stream")
    )
    error_response_mock = AsyncMock()
    error_response_mock.__aenter__ = AsyncMock(return_value=error_response)

    mock_client.stream.return_value = error_response_mock

    with patch("httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(AgentClientError) as exc:
            async for _ in agent_client.astream(QUESTION):
                pass
        assert "500 Internal Server Error" in str(exc.value)


@pytest.mark.asyncio
async def test_acreate_feedback(agent_client):
    """Test asynchronous feedback creation."""
    RUN_ID = "test-run"
    KEY = "test-key"
    SCORE = 0.8
    KWARGS = {"comment": "Great response!"}

    # Test successful response
    mock_response = Response(200, json={}, request=Request("POST", "http://test/feedback"))
    with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
        await agent_client.acreate_feedback(RUN_ID, KEY, SCORE, KWARGS)
        # Verify request
        args, kwargs = mock_post.call_args
        assert kwargs["json"]["run_id"] == RUN_ID
        assert kwargs["json"]["key"] == KEY
        assert kwargs["json"]["score"] == SCORE
        assert kwargs["json"]["kwargs"] == KWARGS

    # Test error response
    error_response = Response(
        500, text="Internal Server Error", request=Request("POST", "http://test/feedback")
    )
    with patch("httpx.AsyncClient.post", return_value=error_response):
        with pytest.raises(AgentClientError) as exc:
            await agent_client.acreate_feedback(RUN_ID, KEY, SCORE)
        assert "500 Internal Server Error" in str(exc.value)


def test_get_history(agent_client):
    """Test chat history retrieval."""
    THREAD_ID = "test-thread"
    HISTORY = {
        "messages": [
            {"type": "human", "content": "What is the weather?"},
            {"type": "ai", "content": "The weather is sunny."},
        ]
    }

    # Mock successful response - defaults to the client's selected agent
    mock_response = Response(200, json=HISTORY, request=Request("POST", "http://test/history"))
    with patch("httpx.post", return_value=mock_response) as mock_post:
        history = agent_client.get_history(THREAD_ID)
        assert isinstance(history, ChatHistory)
        assert len(history.messages) == 2
        assert history.messages[0].type == "human"
        assert history.messages[1].type == "ai"
        # The client's selected agent is used to scope the history request
        assert mock_post.call_args.args[0] == "http://test/test-agent/history"

    # An explicit agent overrides the client's selected agent
    with patch("httpx.post", return_value=mock_response) as mock_post:
        agent_client.get_history(THREAD_ID, agent="chatbot")
        assert mock_post.call_args.args[0] == "http://test/chatbot/history"

    # Test error response
    error_response = Response(
        500, text="Internal Server Error", request=Request("POST", "http://test/history")
    )
    with patch("httpx.post", return_value=error_response):
        with pytest.raises(AgentClientError) as exc:
            agent_client.get_history(THREAD_ID)
        assert "500 Internal Server Error" in str(exc.value)


def test_stream_error_event_is_a_customer_safe_ai_message(agent_client) -> None:
    parsed = agent_client._parse_stream_line(
        'data: {"type": "error", "content": "请求暂时无法完成。错误编号：abc123"}'
    )

    assert isinstance(parsed, ChatMessage)
    assert parsed.type == "ai"
    assert parsed.content == "请求暂时无法完成。错误编号：abc123"
    assert "Internal server error" not in parsed.content


def test_get_ticket_by_thread(agent_client) -> None:
    payload = {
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
    response = Response(
        200,
        json=payload,
        request=Request("GET", "http://test/resolveflow/threads/thread-1/ticket"),
    )
    with patch("httpx.get", return_value=response):
        ticket = agent_client.get_ticket_by_thread("thread-1")

    assert ticket is not None
    assert ticket.assignee_team == "billing-ops"

    not_found = Response(
        404,
        json={"detail": "not found"},
        request=Request("GET", "http://test/resolveflow/threads/missing/ticket"),
    )
    with patch("httpx.get", return_value=not_found):
        assert agent_client.get_ticket_by_thread("missing") is None


def test_list_tickets(agent_client) -> None:
    payload = {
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
    response = Response(
        200,
        json=payload,
        request=Request("GET", "http://test/resolveflow/tickets"),
    )
    with patch("httpx.get", return_value=response) as mock_get:
        queue = agent_client.list_tickets(
            status="waiting_approval",
            assignee_team="billing-ops",
            priority="high",
            overdue=True,
            limit=20,
        )

    assert queue.total == 1
    assert queue.items[0].ticket_id == "ticket-1"
    assert mock_get.call_args.kwargs["params"] == {
        "status": "waiting_approval",
        "assignee_team": "billing-ops",
        "priority": "high",
        "overdue": True,
        "limit": 20,
        "offset": 0,
    }


def test_get_operations_overview(agent_client) -> None:
    payload = {
        "total_open": 3,
        "overdue_count": 1,
        "teams": [
            {"assignee_team": "billing-ops", "open_count": 3, "overdue_count": 1}
        ],
    }
    response = Response(
        200,
        json=payload,
        request=Request("GET", "http://test/resolveflow/operations/overview"),
    )
    with patch("httpx.get", return_value=response):
        overview = agent_client.get_operations_overview()

    assert overview.total_open == 3
    assert overview.teams[0].overdue_count == 1


def test_reassign_ticket(agent_client) -> None:
    payload = {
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
    response = Response(
        200,
        json=payload,
        request=Request("POST", "http://test/resolveflow/tickets/ticket-1/reassign"),
    )
    with patch("httpx.post", return_value=response) as mock_post:
        ticket = agent_client.reassign_ticket(
            "ticket-1", "support-leads", "operator-1", "manual escalation"
        )

    assert ticket.assignee_team == "support-leads"
    assert mock_post.call_args.kwargs["json"] == {
        "assignee_team": "support-leads",
        "reviewer_id": "operator-1",
        "note": "manual escalation",
    }


def test_decide_ticket_approval(agent_client) -> None:
    response = Response(
        200,
        json={"type": "ai", "content": "退款已完成。"},
        request=Request(
            "POST", "http://test/resolveflow/tickets/ticket-1/approval"
        ),
    )
    with patch("httpx.post", return_value=response) as mock_post:
        result = agent_client.decide_ticket_approval(
            "ticket-1",
            approved=True,
            reviewer_id="demo-reviewer",
            note="verified",
        )

    assert result.type == "ai"
    assert result.content == "退款已完成。"
    assert mock_post.call_args.kwargs["json"] == {
        "approved": True,
        "reviewer_id": "demo-reviewer",
        "reviewer_role": "reviewer",
        "note": "verified",
    }


def test_info(agent_client):
    assert agent_client.info is None
    assert agent_client.agent == "test-agent"

    # Mock info response
    test_info = ServiceMetadata(
        default_agent="custom-agent",
        agents=[AgentInfo(key="custom-agent", description="Custom agent")],
        default_model=OpenAIModelName.GPT_5_NANO,
        models=[OpenAIModelName.GPT_5_NANO, OpenAIModelName.GPT_5_MINI],
    )
    test_response = Response(
        200, json=test_info.model_dump(), request=Request("GET", "http://test/info")
    )

    # Update an existing client with info
    with patch("httpx.get", return_value=test_response):
        agent_client.retrieve_info()

    assert agent_client.info == test_info
    assert agent_client.agent == "custom-agent"

    # Test invalid update_agent
    with pytest.raises(AgentClientError) as exc:
        agent_client.update_agent("unknown-agent")
    assert "Agent unknown-agent not found in available agents: custom-agent" in str(exc.value)

    # Test a fresh client with info
    with patch("httpx.get", return_value=test_response):
        agent_client = AgentClient(base_url="http://test")
    assert agent_client.info == test_info
    assert agent_client.agent == "custom-agent"

    # Test error on invoke if no agent set
    agent_client = AgentClient(base_url="http://test", get_info=False)
    with pytest.raises(AgentClientError) as exc:
        agent_client.invoke("test")
    assert "No agent selected. Use update_agent() to select an agent." in str(exc.value)
