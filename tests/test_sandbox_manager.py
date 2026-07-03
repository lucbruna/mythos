"""
Unit Tests for Sandbox Manager (Fable 5-style Code Execution).

Tests cover:
- SandboxResult, SandboxConfig, SandboxStats dataclasses
- SandboxManager initialization and backend detection
- execute_python, execute_javascript, execute_shell
- Safety classification blocking
- No backend available handling
- Callback hooks
- Stats tracking
"""

import time
import unittest
from unittest.mock import MagicMock, patch, PropertyMock


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxResult
# ═══════════════════════════════════════════════════════════════

class TestSandboxResult(unittest.TestCase):

    def test_default_values(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult()
        self.assertFalse(r.success)
        self.assertEqual(r.output, "")
        self.assertEqual(r.error, "")
        self.assertEqual(r.exit_code, -1)
        self.assertEqual(r.backend_used, "")
        self.assertEqual(r.language, "python")

    def test_to_dict(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult(
            success=True, output="print('ok')", exit_code=0,
            execution_time_ms=150.5, backend_used="subprocess",
        )
        d = r.to_dict()
        self.assertTrue(d["success"])
        self.assertEqual(d["output"], "print('ok')")
        self.assertEqual(d["execution_time_ms"], 150.5)
        self.assertFalse(d["blocked"])

    def test_to_dict_blocked(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult(
            success=False, blocked_by="SafetyClassifier",
            blocked_reason="rm -rf / detected",
            classification="malicious",
        )
        d = r.to_dict()
        self.assertTrue(d["blocked"])
        self.assertEqual(d["blocked_by"], "SafetyClassifier")

    def test_summary_success(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult(success=True, execution_time_ms=100, output="hello")
        self.assertIn("OK", r.summary)
        self.assertIn("100ms", r.summary)

    def test_summary_blocked(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult(blocked_by="SafetyClassifier", blocked_reason="Malicious code")
        self.assertIn("Blocked", r.summary)

    def test_summary_timeout(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult(timed_out=True, execution_time_ms=30000)
        self.assertIn("Timeout", r.summary)

    def test_summary_failed(self):
        from core.sandbox_result import SandboxResult
        r = SandboxResult(success=False, exit_code=1, error="SyntaxError")
        self.assertIn("Failed", r.summary)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxConfig
# ═══════════════════════════════════════════════════════════════

class TestSandboxConfig(unittest.TestCase):

    def test_default_values(self):
        from core.sandbox_result import SandboxConfig
        c = SandboxConfig()
        self.assertEqual(c.timeout, 30)
        self.assertEqual(c.memory_mb, 512)
        self.assertFalse(c.network_enabled)
        self.assertEqual(c.language, "python")
        self.assertEqual(c.preferred_backend, "auto")

    def test_custom_values(self):
        from core.sandbox_result import SandboxConfig
        c = SandboxConfig(timeout=60, memory_mb=1024, network_enabled=True,
                          language="javascript", preferred_backend="e2b")
        self.assertEqual(c.timeout, 60)
        self.assertEqual(c.language, "javascript")
        self.assertEqual(c.preferred_backend, "e2b")

    def test_to_dict(self):
        from core.sandbox_result import SandboxConfig
        c = SandboxConfig(timeout=15, language="shell")
        d = c.to_dict()
        self.assertEqual(d["timeout"], 15)
        self.assertEqual(d["language"], "shell")


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxStats
# ═══════════════════════════════════════════════════════════════

class TestSandboxStats(unittest.TestCase):

    def test_default_values(self):
        from core.sandbox_result import SandboxStats
        s = SandboxStats()
        self.assertEqual(s.total_executions, 0)
        self.assertEqual(s.successful, 0)
        self.assertEqual(s.failed, 0)
        self.assertEqual(s.blocked, 0)
        self.assertEqual(s.timed_out, 0)

    def test_mutate_stats(self):
        from core.sandbox_result import SandboxStats
        s = SandboxStats()
        s.total_executions = 10
        s.successful = 7
        s.failed = 2
        s.blocked = 1
        self.assertEqual(s.total_executions, 10)
        self.assertEqual(s.successful, 7)
        self.assertEqual(s.failed, 2)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxBackendType
# ═══════════════════════════════════════════════════════════════

class TestSandboxBackendType(unittest.TestCase):

    def test_constants(self):
        from core.sandbox_result import SandboxBackendType
        self.assertEqual(SandboxBackendType.E2B, "e2b")
        self.assertEqual(SandboxBackendType.DOCKER, "docker")
        self.assertEqual(SandboxBackendType.SUBPROCESS, "subprocess")

    def test_all_returns_all(self):
        from core.sandbox_result import SandboxBackendType
        all_types = SandboxBackendType.all()
        self.assertEqual(len(all_types), 3)
        self.assertIn("e2b", all_types)
        self.assertIn("docker", all_types)
        self.assertIn("subprocess", all_types)


# ═══════════════════════════════════════════════════════════════
# TEST: Sandbox Backend Registry
# ═══════════════════════════════════════════════════════════════

class TestSandboxBackendRegistry(unittest.TestCase):

    def test_get_all_backends(self):
        from core.sandbox_backends import get_all_backends
        backends = get_all_backends()
        self.assertIn("subprocess", backends)
        self.assertEqual(backends["subprocess"].name, "subprocess")

    def test_get_available_backends(self):
        from core.sandbox_backends import get_available_backends
        available = get_available_backends()
        self.assertIn("subprocess", available)

    def test_get_backend_by_name(self):
        from core.sandbox_backends import get_backend
        backend = get_backend("subprocess")
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "subprocess")

    def test_get_nonexistent_backend(self):
        from core.sandbox_backends import get_backend
        backend = get_backend("nonexistent")
        self.assertIsNone(backend)

    def test_auto_select_subprocess_fallback(self):
        from core.sandbox_backends import auto_select_backend
        backend = auto_select_backend()
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "subprocess")


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxManager - Initialization
# ═══════════════════════════════════════════════════════════════

class TestSandboxManagerInit(unittest.TestCase):

    def test_manager_initializes(self):
        from core.sandbox_manager import SandboxManager
        sm = SandboxManager()
        self.assertIsNotNone(sm)
        stats = sm.get_stats()
        self.assertEqual(stats["total_executions"], 0)
        self.assertEqual(stats["successful"], 0)
        self.assertEqual(stats["failed"], 0)
        self.assertEqual(stats["blocked"], 0)

    def test_manager_detects_backends(self):
        from core.sandbox_manager import SandboxManager
        sm = SandboxManager()
        backends = sm.check_backends()
        self.assertIn("subprocess", backends)
        self.assertTrue(backends["subprocess"])

    def test_set_callback_valid(self):
        from core.sandbox_manager import SandboxManager
        sm = SandboxManager()
        def my_callback(data):
            pass
        sm.set_callback("on_execution_start", my_callback)
        sm.set_callback("on_execution_complete", my_callback)
        sm.set_callback("on_blocked", my_callback)

    def test_set_callback_invalid_name(self):
        from core.sandbox_manager import SandboxManager
        sm = SandboxManager()
        sm.set_callback("nonexistent", lambda x: x)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxManager - Execution
# ═══════════════════════════════════════════════════════════════

class TestSandboxManagerExecute(unittest.TestCase):

    def setUp(self):
        from core.sandbox_manager import SandboxManager
        self.sm = SandboxManager()

    def test_execute_python_benign(self):
        result = self.sm.execute_python("print('hello')", timeout=10)
        self.assertTrue(result.success)
        self.assertIn("hello", result.output)
        self.assertEqual(result.language, "python")
        self.assertFalse(result.blocked_by)

    def test_execute_python_with_return_value(self):
        result = self.sm.execute_python("result = 42\nprint(result)", timeout=10)
        self.assertTrue(result.success)
        self.assertIn("42", result.output)

    def test_execute_python_with_error(self):
        result = self.sm.execute_python("1/0", timeout=5)
        self.assertFalse(result.success)
        self.assertIn("ZeroDivisionError", result.error)

    def test_execute_shell_echo(self):
        result = self.sm.execute_shell("echo 'hello world'", timeout=5)
        self.assertTrue(result.success)
        self.assertIn("hello", result.output)

    def test_execute_shell_failure(self):
        result = self.sm.execute_shell("exit 1", timeout=5)
        self.assertFalse(result.success)

    def test_execution_time_tracked(self):
        result = self.sm.execute_python("print('hello')", timeout=10)
        self.assertGreater(result.execution_time_ms, 0)

    def test_execution_with_custom_timeout(self):
        result = self.sm.execute_python("print('ok')", timeout=30)
        self.assertTrue(result.success)

    def test_shell_execution_default_backend(self):
        result = self.sm.execute_shell("echo 'test'", timeout=5)
        self.assertEqual(result.backend_used, "subprocess")

    def test_python_multiple_executions(self):
        for i in range(3):
            result = self.sm.execute_python(f"print({i})", timeout=5)
            self.assertTrue(result.success)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxManager - Safety Classification Blocking
# ═══════════════════════════════════════════════════════════════

class TestSandboxManagerBlocking(unittest.TestCase):

    def setUp(self):
        from core.sandbox_manager import SandboxManager
        self.sm = SandboxManager()

    def test_block_format_c(self):
        """format C: should be blocked by safety classifier."""
        result = self.sm.execute_shell("format C:", timeout=5)
        self.assertFalse(result.success)
        self.assertTrue(result.blocked_by)
        self.assertIn("SafetyClassifier", result.blocked_by)

    def test_block_shutdown(self):
        """shutdown should be blocked."""
        result = self.sm.execute_shell("shutdown now", timeout=5)
        self.assertFalse(result.success)
        self.assertTrue(result.blocked_by)

    def test_block_env_dump_python(self):
        """Dumping all env vars should be blocked."""
        result = self.sm.execute_python(
            "import os\nfor k, v in os.environ.items():\n    print(k, v)",
            timeout=10
        )
        self.assertFalse(result.success)
        self.assertTrue(result.blocked_by)

    def test_block_nmap(self):
        """Nmap should be blocked."""
        result = self.sm.execute_shell("nmap -sV 127.0.0.1", timeout=5)
        self.assertFalse(result.success)
        self.assertTrue(result.blocked_by)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxManager - Stats Tracking
# ═══════════════════════════════════════════════════════════════

class TestSandboxManagerStats(unittest.TestCase):

    def setUp(self):
        from core.sandbox_manager import SandboxManager
        self.sm = SandboxManager()

    def test_stats_after_execution(self):
        self.sm.execute_python("print('ok')", timeout=5)
        stats = self.sm.get_stats()
        self.assertEqual(stats["total_executions"], 1)
        self.assertEqual(stats["successful"], 1)
        self.assertEqual(stats["failed"], 0)
        self.assertEqual(stats["blocked"], 0)

    def test_stats_after_failure(self):
        self.sm.execute_python("1/0", timeout=5)
        stats = self.sm.get_stats()
        self.assertEqual(stats["total_executions"], 1)
        self.assertEqual(stats["failed"], 1)

    def test_stats_after_blocked(self):
        self.sm.execute_shell("format C:", timeout=5)
        stats = self.sm.get_stats()
        self.assertEqual(stats["total_executions"], 1)
        self.assertEqual(stats["blocked"], 1)

    def test_stats_multiple_executions(self):
        for _ in range(5):
            self.sm.execute_python("print('ok')", timeout=5)
        stats = self.sm.get_stats()
        self.assertEqual(stats["total_executions"], 5)
        self.assertEqual(stats["successful"], 5)

    def test_stats_by_backend(self):
        self.sm.execute_python("print('ok')", timeout=5)
        stats = self.sm.get_stats()
        self.assertIn("by_backend", stats)
        self.assertIn("subprocess", stats["by_backend"])

    def test_stats_by_language(self):
        self.sm.execute_python("print('ok')", timeout=5)
        stats = self.sm.get_stats()
        self.assertIn("by_language", stats)
        self.assertIn("python", stats["by_language"])

    def test_stats_avg_time(self):
        self.sm.execute_python("print('ok')", timeout=5)
        stats = self.sm.get_stats()
        self.assertGreater(stats["avg_execution_time_ms"], 0)

    def test_stats_after_timeout(self):
        self.sm.execute_python("import time; time.sleep(10)", timeout=1)
        stats = self.sm.get_stats()
        self.assertEqual(stats["total_executions"], 1)
        self.assertEqual(stats["timed_out"], 1)

    def test_get_status(self):
        self.sm.execute_python("print('ok')", timeout=5)
        status = self.sm.get_status()
        self.assertIn("sandbox", status)
        self.assertIn("backends", status)
        self.assertEqual(status["sandbox"]["successful"], 1)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxManager - Callback Hooks
# ═══════════════════════════════════════════════════════════════

class TestSandboxManagerCallbacks(unittest.TestCase):

    def setUp(self):
        from core.sandbox_manager import SandboxManager
        self.sm = SandboxManager()
        self.start_called = False
        self.complete_called = False
        self.blocked_called = False

    def test_execution_start_callback(self):
        def on_start(lang, length):
            self.start_called = True
            self.assertEqual(lang, "python")
            self.assertGreater(length, 0)
        self.sm.set_callback("on_execution_start", on_start)
        self.sm.execute_python("print('ok')", timeout=5)
        self.assertTrue(self.start_called)

    def test_execution_complete_callback(self):
        def on_complete(result):
            self.complete_called = True
            self.assertTrue(result.success)
        self.sm.set_callback("on_execution_complete", on_complete)
        self.sm.execute_python("print('ok')", timeout=5)
        self.assertTrue(self.complete_called)

    def test_blocked_callback(self):
        def on_blocked(result):
            self.blocked_called = True
            self.assertTrue(result.blocked_by)
        self.sm.set_callback("on_blocked", on_blocked)
        self.sm.execute_shell("format C:", timeout=5)
        self.assertTrue(self.blocked_called)

    def test_callback_not_called_for_normal(self):
        def on_blocked(result):
            self.blocked_called = True
        self.sm.set_callback("on_blocked", on_blocked)
        self.sm.execute_python("print('ok')", timeout=5)
        self.assertFalse(self.blocked_called)


# ═══════════════════════════════════════════════════════════════
# TEST: SandboxManager - Language Specific
# ═══════════════════════════════════════════════════════════════

class TestSandboxManagerLanguage(unittest.TestCase):

    def test_execute_python_works(self):
        """Python execution is always available."""
        from core.sandbox_manager import SandboxManager
        sm = SandboxManager()
        result = sm.execute_python("print('Python OK')", timeout=5)
        self.assertTrue(result.success)
        self.assertEqual(result.language, "python")

    def test_execute_shell_with_stdout(self):
        """Shell execution is always available."""
        from core.sandbox_manager import SandboxManager
        sm = SandboxManager()
        result = sm.execute_shell("echo 'Shell OK'", timeout=5)
        self.assertTrue(result.success)
        self.assertEqual(result.language, "shell")


if __name__ == "__main__":
    unittest.main()
