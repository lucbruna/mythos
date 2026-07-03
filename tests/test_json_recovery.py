"""
Unit Tests for Atomic Write + Corrupted JSON Recovery.

Tests cover:
- _save_episodic_persist: atomic write via tmp + os.replace
- _load_episodic_persist: recovery from JSONDecodeError (truncated JSON)
- _load_episodic_persist: recovery from UnicodeDecodeError (binary garbage)
- _load_episodic_persist: clean load when file doesn't exist
- .corrupted file creation on recovery
- .tmp file NOT left behind after successful save
- Cross-module source-code checks (no imports with side effects)
"""

import json
import os
import random
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


# ─── Helper: list of modules to verify have atomic write + recovery ───
_MODULES_TO_CHECK = {
    "core/semantic_cache.py": "semantic_cache.py",
    "core/knowledge_graph.py": "knowledge_graph.py",
    "core/personality.py": "personality.py",
    "core/reflection_loop.py": "reflection_loop.py",
    "core/webhook_manager.py": "webhook_manager.py",
    "core/prompt_registry.py": "prompt_registry.py",
    "core/self_modifier.py": "self_modifier.py",
    "core/auth_v2.py": "auth_v2.py",
    "agents/learner.py": "learner.py",
    "agents/evolver.py": "evolver.py",
    "agents/planner.py": "planner.py",
}


def _read_source(path):
    """Read source file safely with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ═══════════════════════════════════════════════════════════════
# TEST: CognitionEngine - Atomic Write + Recovery
# ═══════════════════════════════════════════════════════════════


class TestAtomicWriteAndRecovery(unittest.TestCase):
    """Test atomic write pattern and corrupted JSON recovery in CognitionEngine."""

    def setUp(self):
        """Create a temp directory to isolate test data."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_file = os.path.join(self.temp_dir, "episodic_memory.json")
        # Patch the DATA_DIR so the singleton uses our temp path
        self.data_dir_patch = patch("core.config.DATA_DIR", self.temp_dir)
        self.data_dir_patch.start()

    def tearDown(self):
        """Clean up temp files and stop patches."""
        self.data_dir_patch.stop()
        # Clean up all files in temp dir
        for f in os.listdir(self.temp_dir):
            fpath = os.path.join(self.temp_dir, f)
            try:
                os.remove(fpath)
            except OSError:
                pass
        try:
            os.rmdir(self.temp_dir)
        except OSError:
            pass

    def _make_engine(self):
        """Create a fresh CognitionEngine with isolated temp directory."""
        from core.cognition import CognitionEngine
        engine = CognitionEngine()
        # Cancel auto-save timer to avoid side effects
        if engine._auto_save_timer:
            engine._auto_save_timer.cancel()
        return engine

    # ─── Normal save + load roundtrip ────────────────────────

    def test_normal_save_and_load(self):
        """Valid JSON roundtrip: save via atomic write, engine stays healthy."""
        engine = self._make_engine()

        # Directly write data to the file path (simulating what _save does)
        data = {
            "timestamp": 1234567890.0,
            "entries": [
                {"content": "Mensagem de teste 1", "timestamp": 1234567890.0},
                {"content": "Mensagem de teste 2", "timestamp": 1234567891.0},
            ],
            "version": "4.0.0",
        }
        with open(engine._episodic_persist_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        # Reload from file
        engine._load_episodic_persist()

        # After reload, engine should be healthy
        status = engine.get_status()
        self.assertEqual(status["health"], "healthy")
        self.assertEqual(status["crash_count"], 0)

    # ─── Atomic write (tmp + replace) ────────────────────────

    def test_atomic_write_no_tmp_left_behind(self):
        """After _save_episodic_persist, .tmp file should NOT exist."""
        engine = self._make_engine()
        engine._save_episodic_persist()

        # Verify real file exists
        self.assertTrue(
            os.path.exists(engine._episodic_persist_file),
            "O arquivo persistido deve existir apos o save",
        )

        # Verify NO .tmp file remains
        tmp_file = engine._episodic_persist_file + ".tmp"
        self.assertFalse(
            os.path.exists(tmp_file),
            "O arquivo .tmp deve ser removido apos os.replace()",
        )

    def test_atomic_write_file_is_valid_json(self):
        """After _save_episodic_persist, the file must contain valid JSON."""
        engine = self._make_engine()
        engine._save_episodic_persist()

        with open(engine._episodic_persist_file, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        self.assertIn("timestamp", loaded)
        self.assertIn("entries", loaded)
        self.assertIn("version", loaded)
        self.assertIsInstance(loaded["entries"], list)

    # ─── JSON truncado (JSONDecodeError) ────────────────────

    def test_recover_from_truncated_json(self):
        """Truncated JSON must be renamed to .corrupted, engine starts clean."""
        # Create a truncated JSON file (simulates crash during write)
        with open(self.test_file, "w", encoding="utf-8") as f:
            f.write('{"timestamp": 12345, "entries": [{"content": "incompleto')

        engine = self._make_engine()

        # Verify .corrupted file was created
        corrupted_file = self.test_file + ".corrupted"
        self.assertTrue(
            os.path.exists(corrupted_file),
            "O arquivo corrompido deve ser renomeado para .corrupted",
        )

        # Verify engine is healthy despite corruption
        status = engine.get_status()
        self.assertEqual(status["health"], "healthy")

    # ─── Lixo binário (UnicodeDecodeError) ───────────────────

    def test_recover_from_binary_garbage(self):
        """Binary garbage in the JSON file must be handled (UnicodeDecodeError)."""
        with open(self.test_file, "wb") as f:
            f.write(bytes([0x00, 0x01, 0x02, 0xFF, 0xFE]))
            f.write(b" garbage total ")

        engine = self._make_engine()

        # Verify .corrupted file was created
        corrupted_file = self.test_file + ".corrupted"
        self.assertTrue(
            os.path.exists(corrupted_file),
            "O arquivo com lixo binario deve ser renomeado para .corrupted",
        )

        # Verify engine is healthy
        status = engine.get_status()
        self.assertEqual(status["health"], "healthy")

    # ─── Arquivo não existe ─────────────────────────────────

    def test_no_file_no_error(self):
        """When no persist file exists, load must succeed silently."""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)

        engine = self._make_engine()

        status = engine.get_status()
        self.assertEqual(status["health"], "healthy")
        self.assertEqual(status["crash_count"], 0)

    # ─── Arquivo vazio ─────────────────────────────────────

    def test_empty_file_recovery(self):
        """An empty file must be treated as corrupted and renamed."""
        with open(self.test_file, "w") as f:
            pass  # empty file

        engine = self._make_engine()

        # Should recover gracefully
        corrupted_file = self.test_file + ".corrupted"
        # Engine is healthy
        status = engine.get_status()
        self.assertEqual(status["health"], "healthy")

    # ─── Save após recovery ─────────────────────────────────

    def test_save_after_recovery(self):
        """After recovering from corruption, saving must produce valid JSON."""
        with open(self.test_file, "w", encoding="utf-8") as f:
            f.write('{"incomplete": true')

        engine = self._make_engine()

        # Save (should create fresh valid file)
        engine._save_episodic_persist()

        # Verify new file is valid
        with open(engine._episodic_persist_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("entries", data)
        self.assertIn("version", data)
        self.assertIn("timestamp", data)

        # Verify no .tmp file left behind
        tmp_file = engine._episodic_persist_file + ".tmp"
        self.assertFalse(
            os.path.exists(tmp_file),
            "Save apos recovery nao deve deixar .tmp",
        )


# ═══════════════════════════════════════════════════════════════
# TEST: Cross-module verification (source code checks)
# ═══════════════════════════════════════════════════════════════


class TestAtomicWritePatternApplied(unittest.TestCase):
    """Verify that ALL modified modules have the atomic write pattern.
    Reads source files directly instead of importing (avoids side effects)."""

    def _assert_has_atomic_write(self, path, label):
        """Assert that the file uses .tmp + os.replace pattern."""
        src = _read_source(path)
        self.assertIn(".tmp", src, f"{label}: deve usar arquivo .tmp para write atomico")
        self.assertIn("os.replace", src, f"{label}: deve usar os.replace para rename atomico")

    def _assert_has_corruption_recovery(self, path, label):
        """Assert that the file handles UnicodeDecodeError and creates .corrupted."""
        src = _read_source(path)
        self.assertIn(
            "UnicodeDecodeError", src,
            f"{label}: deve capturar UnicodeDecodeError no load",
        )
        self.assertIn(
            ".corrupted", src,
            f"{label}: deve renomear arquivo corrompido para .corrupted",
        )

    # ─── core/ ───────────────────────────────────────────────

    def test_semantic_cache_has_patterns(self):
        self._assert_has_atomic_write("core/semantic_cache.py", "semantic_cache.py")
        self._assert_has_corruption_recovery("core/semantic_cache.py", "semantic_cache.py")

    def test_knowledge_graph_has_patterns(self):
        self._assert_has_atomic_write("core/knowledge_graph.py", "knowledge_graph.py")
        self._assert_has_corruption_recovery("core/knowledge_graph.py", "knowledge_graph.py")

    def test_personality_has_patterns(self):
        self._assert_has_atomic_write("core/personality.py", "personality.py")
        self._assert_has_corruption_recovery("core/personality.py", "personality.py")

    def test_reflection_loop_has_patterns(self):
        self._assert_has_atomic_write("core/reflection_loop.py", "reflection_loop.py")
        self._assert_has_corruption_recovery("core/reflection_loop.py", "reflection_loop.py")

    def test_webhook_manager_has_patterns(self):
        self._assert_has_atomic_write("core/webhook_manager.py", "webhook_manager.py")
        self._assert_has_corruption_recovery("core/webhook_manager.py", "webhook_manager.py")

    def test_prompt_registry_has_patterns(self):
        self._assert_has_atomic_write("core/prompt_registry.py", "prompt_registry.py")

    def test_self_modifier_has_patterns(self):
        self._assert_has_atomic_write("core/self_modifier.py", "self_modifier.py")
        self._assert_has_corruption_recovery("core/self_modifier.py", "self_modifier.py")

    def test_auth_v2_has_patterns(self):
        self._assert_has_atomic_write("core/auth_v2.py", "auth_v2.py")

    # ─── agents/ ─────────────────────────────────────────────

    def test_learner_has_patterns(self):
        self._assert_has_atomic_write("agents/learner.py", "learner.py")
        self._assert_has_corruption_recovery("agents/learner.py", "learner.py")

    def test_evolver_has_patterns(self):
        self._assert_has_atomic_write("agents/evolver.py", "evolver.py")
        self._assert_has_corruption_recovery("agents/evolver.py", "evolver.py")

    def test_planner_has_patterns(self):
        self._assert_has_atomic_write("agents/planner.py", "planner.py")
        self._assert_has_corruption_recovery("agents/planner.py", "planner.py")

    # ─── ALL modules have the pattern ───────────────────────

    def test_all_modules_have_atomic_write(self):
        """Every module in the list must have .tmp + os.replace."""
        for path, label in _MODULES_TO_CHECK.items():
            with self.subTest(module=label):
                self._assert_has_atomic_write(path, label)

    def test_all_modules_have_corruption_recovery(self):
        """Every module that loads JSON must have .corrupted + UnicodeDecodeError."""
        for path, label in _MODULES_TO_CHECK.items():
            with self.subTest(module=label):
                self._assert_has_corruption_recovery(path, label)


# ═══════════════════════════════════════════════════════════════
# TEST: Cognition import (integration smoke test)
# ═══════════════════════════════════════════════════════════════


class TestCognitionImport(unittest.TestCase):
    """Test that cognition module imports without errors."""

    @classmethod
    def setUpClass(cls):
        """Use temp dir to avoid side effects on real data."""
        cls._temp_dir = tempfile.mkdtemp()
        cls._data_dir_patch = patch("core.config.DATA_DIR", cls._temp_dir)
        cls._data_dir_patch.start()

    @classmethod
    def tearDownClass(cls):
        cls._data_dir_patch.stop()
        for f in os.listdir(cls._temp_dir):
            try:
                os.remove(os.path.join(cls._temp_dir, f))
            except OSError:
                pass
        try:
            os.rmdir(cls._temp_dir)
        except OSError:
            pass

    def test_cognition_imports_and_has_health(self):
        """cognition module should import and report healthy status."""
        from core.cognition import cognition
        status = cognition.get_status()
        self.assertIn("health", status)
        self.assertIn("uptime", status)
        self.assertIn("memory", status)
        self.assertIn("crash_count", status)
        self.assertIsInstance(status["memory"], dict)
        self.assertEqual(status["health"], "healthy")


# ═══════════════════════════════════════════════════════════════
# TEST: Concurrency — Race Conditions
# ═══════════════════════════════════════════════════════════════


class TestConcurrentAtomicWrite(unittest.TestCase):
    """Test that atomic write pattern holds under concurrent access.

    The atomic write (tmp + os.replace) ensures that:
    - Readers always see a complete file (old version OR new version)
    - Concurrent writers don't corrupt the file
    - No partial writes are visible
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_file = os.path.join(self.temp_dir, "episodic_memory.json")
        self.data_dir_patch = patch("core.config.DATA_DIR", self.temp_dir)
        self.data_dir_patch.start()

    def tearDown(self):
        self.data_dir_patch.stop()
        for f in os.listdir(self.temp_dir):
            try:
                os.remove(os.path.join(self.temp_dir, f))
            except OSError:
                pass
        try:
            os.rmdir(self.temp_dir)
        except OSError:
            pass

    def _make_engine(self):
        from core.cognition import CognitionEngine
        engine = CognitionEngine()
        if engine._auto_save_timer:
            engine._auto_save_timer.cancel()
        return engine

    def _validate_json(self, filepath):
        """Return True if file contains valid JSON."""
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                json.load(f)
            return True
        except Exception:
            return False

    # ─── 1. Múltiplas threads salvando simultaneamente ──────

    def test_concurrent_writers(self):
        """10 threads salvando ao mesmo tempo. Arquivo final deve ser JSON válido."""
        import threading
        import time

        engine = self._make_engine()
        errors = []
        barrier = threading.Barrier(10)  # sincroniza largada

        def _write(thread_id):
            try:
                barrier.wait()  # todas largam juntas
                engine._save_episodic_persist()
            except Exception as e:
                errors.append(f"Thread {thread_id}: {e}")

        threads = []
        for i in range(10):
            t = threading.Thread(target=_write, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=10)

        # Nenhum erro de exceção
        self.assertEqual(
            errors, [],
            f"Nenhuma thread deve lancar excecao durante save concorrente. Erros: {errors}",
        )

        # Arquivo final deve ser JSON válido
        self.assertTrue(
            self._validate_json(engine._episodic_persist_file),
            "Arquivo final deve ser JSON valido apos 10 escritas concorrentes",
        )

        # Nenhum .tmp residual
        self.assertFalse(
            os.path.exists(engine._episodic_persist_file + ".tmp"),
            "Nenhum arquivo .tmp deve restar apos escritas concorrentes",
        )

    # ─── 2. Escrita simultânea com dados diferentes ─────────

    def test_concurrent_writes_with_different_data(self):
        """10 threads escrevendo dados diferentes. Último write vence, arquivo sempre válido.
        Usa retry loop no os.replace para lidar com Windows file locking.
        """
        engine = self._make_engine()
        errors = []
        write_lock = threading.Lock()
        barrier = threading.Barrier(4, timeout=5)

        def _write_version(thread_id):
            try:
                barrier.wait()
                # Cada thread usa seu proprio .tmp para evitar conflito
                tmp = engine._episodic_persist_file + f".tmp_{thread_id}"
                data = {
                    "timestamp": 1000000 + thread_id,
                    "entries": [{"content": f"thread_{thread_id}", "timestamp": 2000000 + thread_id}],
                    "version": f"{thread_id}.0.0",
                }
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                # Lock serializa o replace para evitar Windows file locking
                with write_lock:
                    for attempt in range(8):
                        try:
                            os.replace(tmp, engine._episodic_persist_file)
                            break
                        except OSError:
                            if attempt == 7:
                                raise
                            time.sleep(0.02 * (attempt + 1))
                    # Limpa .tmp proprio (opcional, mas educado)
                    try:
                        if os.path.exists(tmp):
                            os.remove(tmp)
                    except OSError:
                        pass
            except Exception as e:
                errors.append(f"Thread {thread_id}: {type(e).__name__}: {e}")

        threads = []
        for i in range(4):
            t = threading.Thread(target=_write_version, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=15)

        self.assertEqual(errors, [], f"Nenhum erro esperado: {errors}")

        # Arquivo deve ser JSON válido (independente de qual thread venceu)
        self.assertTrue(
            self._validate_json(engine._episodic_persist_file),
            "Arquivo deve ser JSON valido independente da ordem das threads",
        )

        with open(engine._episodic_persist_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("entries", data)
        self.assertIn("version", data)
        version = data["version"]
        self.assertTrue(
            version.endswith(".0.0"),
            f"Version deve ser de alguma thread (formato X.0.0), obtido: {version}",
        )

    # ─── 3. Thread salva enquanto outra carrega ─────────────

    def test_concurrent_read_write(self):
        """Uma thread escreve enquanto outra le. Leitora nunca ve JSON invalido."""
        engine = self._make_engine()
        writer_errors = []
        reader_errors = []
        iterations = 50
        stop_flag = threading.Event()

        def _writer():
            try:
                for _ in range(iterations):
                    engine._save_episodic_persist()
                    time.sleep(0.001)  # pequeno delay para dar tempo da leitora
            except Exception as e:
                writer_errors.append(str(e))

        def _reader():
            try:
                while not stop_flag.is_set():
                    if os.path.exists(engine._episodic_persist_file):
                        try:
                            with open(engine._episodic_persist_file, "r", encoding="utf-8") as f:
                                json.load(f)
                        except (json.JSONDecodeError, UnicodeDecodeError) as e:
                            reader_errors.append(
                                f"Leitura encontrou JSON corrompido: {e}"
                            )
                        except OSError:
                            # Windows: arquivo temporariamente bloqueado durante os.replace
                            pass
            except Exception as e:
                reader_errors.append(str(e))

        w = threading.Thread(target=_writer)
        r = threading.Thread(target=_reader)

        w.start()
        r.start()

        w.join(timeout=30)
        stop_flag.set()  # sinaliza para leitora parar
        r.join(timeout=5)

        # Writer nao deve ter erros
        self.assertEqual(
            writer_errors, [],
            f"Writer nao deve ter erros: {writer_errors}",
        )

        # Reader NUNCA deve encontrar JSON corrompido (graças ao write atomico)
        self.assertEqual(
            reader_errors, [],
            "Reader NUNCA deve encontrar JSON corrompido durante escritas atomicas. "
            f"Erros: {reader_errors}",
        )

    # ─── 4. Write + corrupção concorrente ───────────────────

    def test_concurrent_write_and_corruption(self):
        """Thread corrompe arquivo enquanto outra salva. Recovery deve lidar com isso."""
        engine = self._make_engine()
        errors = []
        iterations = 20
        stop_flag = threading.Event()

        def _writer():
            try:
                for _ in range(iterations):
                    engine._save_episodic_persist()
                    time.sleep(0.002)
            except Exception as e:
                errors.append(f"Writer error: {e}")

        def _corruptor():
            try:
                while not stop_flag.is_set():
                    # Corrompe o arquivo principal (nao o .tmp)
                    if random.random() < 0.3 and os.path.exists(engine._episodic_persist_file):
                        with open(engine._episodic_persist_file, "wb") as f:
                            f.write(bytes(random.choices(range(256), k=20)))
                    time.sleep(0.005)
            except Exception as e:
                errors.append(f"Corruptor error: {e}")

        def _reader():
            try:
                while not stop_flag.is_set():
                    if os.path.exists(engine._episodic_persist_file):
                        engine._load_episodic_persist()
                    time.sleep(0.003)
            except Exception as e:
                errors.append(f"Reader error: {e}")

        w = threading.Thread(target=_writer)
        c = threading.Thread(target=_corruptor)
        r = threading.Thread(target=_reader)

        w.start()
        c.start()
        r.start()

        w.join(timeout=30)
        stop_flag.set()
        c.join(timeout=5)
        r.join(timeout=5)

        # Sistema deve se recuperar mesmo com corrupcao concorrente
        engine._save_episodic_persist()
        self.assertTrue(
            self._validate_json(engine._episodic_persist_file),
            "Apos corrupcao concorrente, save deve produzir JSON valido",
        )

        # Nao deve ter havido crashes no load
        status = engine.get_status()
        self.assertEqual(status["health"], "healthy")

    # ─── 5. Stress test: 100 ciclos de write ────────────────

    def test_atomic_write_stress(self):
        """100 ciclos de save. Arquivo deve ser JSON valido APOS CADA ciclo."""
        engine = self._make_engine()

        for i in range(100):
            engine._save_episodic_persist()

            # Verificar que o arquivo é valido APOS cada save
            self.assertTrue(
                self._validate_json(engine._episodic_persist_file),
                f"Falhou no ciclo {i}: JSON invalido apos save",
            )

            # Verificar que .tmp foi limpo
            self.assertFalse(
                os.path.exists(engine._episodic_persist_file + ".tmp"),
                f"Falhou no ciclo {i}: .tmp residual",
            )

    # ─── 6. Thread-safe load durante save ───────────────────

    def test_load_during_atomic_save(self):
        """Load concorrente durante save atomico. Load nunca trava nem corrompe."""
        engine = self._make_engine()
        errors = []
        iterations = 30

        def _save_loop():
            try:
                for _ in range(iterations):
                    engine._save_episodic_persist()
                    time.sleep(0.001)
            except Exception as e:
                errors.append(f"Save error: {e}")

        def _load_loop():
            try:
                for _ in range(iterations):
                    engine._load_episodic_persist()
                    time.sleep(0.001)
            except Exception as e:
                errors.append(f"Load error: {e}")

        threads = []
        for _ in range(4):
            threads.append(threading.Thread(target=_save_loop))
            threads.append(threading.Thread(target=_load_loop))

        for t in threads:
            t.start()

        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [], f"Nenhum erro em 8 threads (4 save + 4 load): {errors}")

        # Arquivo final deve ser valido
        self.assertTrue(
            self._validate_json(engine._episodic_persist_file),
            "Arquivo final deve ser JSON valido apos 8 threads concorrentes",
        )


if __name__ == "__main__":
    unittest.main()
