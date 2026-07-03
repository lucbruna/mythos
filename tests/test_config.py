"""Tests for core configuration module."""

import pytest
from core import config


class TestConfig:
    def test_required_settings(self):
        assert hasattr(config, 'VERSION')
        assert hasattr(config, 'APP_NAME')
        assert hasattr(config, 'BASE_DIR')

    def test_inference_backend(self):
        assert hasattr(config, 'INFERENCE_BACKEND')
        assert config.INFERENCE_BACKEND in ('auto', 'vllm', 'sglang', 'llama_cpp')

    def test_directories_exist(self):
        assert hasattr(config, 'MODELS_DIR')
        assert hasattr(config, 'DATA_DIR')
        assert hasattr(config, 'WORKSPACE_DIR')

    def test_sandbox_config(self):
        assert hasattr(config, 'SANDBOX_BACKEND')

    def test_flash_attention(self):
        assert hasattr(config, 'MODEL_FLASH_ATTN')
        assert isinstance(config.MODEL_FLASH_ATTN, bool)

    def test_context_window(self):
        assert hasattr(config, 'MODEL_CONTEXT_SIZE')
        assert config.MODEL_CONTEXT_SIZE >= 4096


class TestSafeUtils:
    def test_import_safe_utils(self):
        from core.safe_utils import safe_exec, SafeContext
        assert callable(safe_exec)
        assert SafeContext is not None

    def test_safe_context_suppresses(self):
        from core.safe_utils import SafeContext
        with SafeContext("test"):
            raise ValueError("expected")
