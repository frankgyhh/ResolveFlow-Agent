import pytest
from streamlit.testing.v1 import AppTest

from client import AgentClient


@pytest.mark.docker
def test_service_with_fake_model():
    """Test the service using the fake model.

    This test requires the service container to be running with USE_FAKE_MODEL=true
    """
    client = AgentClient("http://0.0.0.0", agent="chatbot")
    response = client.invoke("Tell me a joke?", model="fake")
    assert response.type == "ai"
    assert response.content == "This is a test response from the fake model."


@pytest.mark.docker
def test_service_with_app():
    """Test that the ResolveFlow customer workspace loads against the service.

    This test requires the service container to be running with USE_FAKE_MODEL=true
    """
    at = AppTest.from_file("../../src/streamlit_app.py").run()
    assert not at.exception
    assert len(at.chat_input) == 1
    assert at.chat_input[0].placeholder.startswith("描述客户问题")
    assert any(button.label == "查询我的订单" for button in at.button)
