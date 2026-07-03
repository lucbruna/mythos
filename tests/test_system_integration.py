"""Integration tests for the MYTHOS AI system core."""

import pytest


class TestSystemIntegration:
    def test_core_imports(self):
        from core import config
        from core.safe_utils import safe_exec, SafeContext
        from core.log_manager import log_manager
        assert config is not None

    def test_safe_exec_decorator(self):
        from core.safe_utils import safe_exec

        @safe_exec(message="test_fail")
        def failing_func():
            raise ValueError("expected")

        result = failing_func()
        assert result is None

    def test_session_manager_import(self):
        from core.session_manager import SessionManager
        sm = SessionManager()
        assert sm is not None

    def test_learning_module(self):
        from core.learning import learning
        stats = learning.get_stats_summary()
        assert isinstance(stats, dict)

    def test_basic_imports(self):
        """Verify all core modules import without error."""
        modules = [
            'core.config',
            'core.safe_utils',
            'core.log_manager',
        ]
        for mod_name in modules:
            __import__(mod_name)
