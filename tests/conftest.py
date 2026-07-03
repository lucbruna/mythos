"""Shared pytest fixtures and configuration."""
import pytest


@pytest.fixture(scope="session")
def event_loop():
    """Create a single event loop for all async tests."""
    import asyncio
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def temp_dir(tmp_path):
    """Provide a temporary directory for test artifacts."""
    yield tmp_path


@pytest.fixture
def mock_config():
    """Minimal config for testing."""
    return type("MockConfig", (), {
        "DEBUG": False,
        "PORT": 8000,
        "HOST": "0.0.0.0",
        "MODEL_FLASH_ATTN": True,
        "CONTEXT_WINDOW": 4096,
        "INFERENCE_BACKEND": "llama_cpp",
    })()


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
