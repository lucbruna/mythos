import os
import logging
logger = logging.getLogger(__name__)
import json
import time
import asyncio
import threading

from web.admin_panel import admin_panel


def start_broadcaster(sio, loop_ref):
    _live_sys_cache = {}
    _live_cache_ttl = 4
    _live_last_sys_update = [0.0]

    def _run():
        _sys_counter = 0
        while True:
            try:
                time.sleep(2)
                _sys_counter += 1
                sys_data = {}
                now = time.time()

                if now - _live_last_sys_update[0] >= _live_cache_ttl:
                    try:
                        import psutil
                        sys_data["cpu_percent"] = psutil.cpu_percent(interval=0)
                        mem = psutil.virtual_memory()
                        sys_data["ram_percent"] = mem.percent
                        sys_data["ram_used_gb"] = round(mem.used / (1024**3), 1)
                        sys_data["ram_total_gb"] = round(mem.total / (1024**3), 1)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                    try:
                        import pynvml
                        try:
                            pynvml.nvmlInit()
                            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                            name = pynvml.nvmlDeviceGetName(handle)
                            sys_data["gpu_vram_percent"] = round(mem_info.used / mem_info.total * 100, 1) if mem_info.total > 0 else 0
                            sys_data["gpu_name"] = name.decode() if isinstance(name, bytes) else name
                            sys_data["gpu_util_percent"] = util.gpu
                        except Exception:
                            logger.warning("except Exception suppressed", exc_info=True)
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                    sys_data["uptime_seconds"] = round(now - admin_panel.start_time, 1)
                    sys_data["timestamp"] = now
                    _live_last_sys_update[0] = now
                    _live_sys_cache.update(sys_data)
                    _live_sys_cache["uptime_seconds"] = sys_data["uptime_seconds"]
                    _live_sys_cache["timestamp"] = now
                else:
                    sys_data = dict(_live_sys_cache)
                    sys_data["uptime_seconds"] = round(now - admin_panel.start_time, 1)
                    sys_data["timestamp"] = now

                loop = loop_ref()
                if loop and loop.is_running():
                    asyncio.run_coroutine_threadsafe(sio.emit('live_system_update', sys_data), loop)

                if _sys_counter % 4 == 0:
                    fable5_data = {}
                    try:
                        from core.sandbox_manager import sandbox_manager
                        fable5_data["sandbox"] = sandbox_manager.get_stats()
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                    try:
                        from core.safety_classifier import safety_classifier
                        fable5_data["safety_classifier"] = safety_classifier.get_stats()
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                    try:
                        from core.self_verification import self_verification
                        fable5_data["self_verification"] = self_verification.get_stats()
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                    try:
                        from core.adversarial_agent import adversarial_agent
                        fable5_data["adversarial_agent"] = adversarial_agent.get_status()
                    except Exception:
                        logger.warning("except Exception suppressed", exc_info=True)
                    fable5_data["timestamp"] = now
                    if len(fable5_data) > 1 and loop and loop.is_running():
                        asyncio.run_coroutine_threadsafe(sio.emit('live_fable5_update', fable5_data), loop)
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread
