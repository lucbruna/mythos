import json
import logging
logger = logging.getLogger(__name__)
import os
import time
import threading
import pickle
import zlib
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field, asdict
from pathlib import Path

from core import config


@dataclass
class AgentCheckpoint:
    agent_name: str
    state_type: str
    data: Dict[str, Any]
    timestamp: float = 0.0
    version: int = 1
    parent_task_id: str = ""


@dataclass
class LongHorizonMission:
    mission_id: str
    description: str
    created_at: float = 0.0
    updated_at: float = 0.0
    status: str = "pending"
    steps: List[Dict] = field(default_factory=list)
    current_step: int = 0
    results: List[Dict] = field(default_factory=list)
    accumulated_context: str = ""
    checkpoint_path: str = ""


class CheckpointManager:
    def __init__(self, base_dir: str = None) -> None:
        self._lock = threading.Lock()
        self._base_dir = Path(base_dir or os.path.join(config.DATA_DIR, "checkpoints"))
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._missions: Dict[str, LongHorizonMission] = {}
        self._stats = {
            "total_checkpoints": 0,
            "total_restores": 0,
            "active_missions": 0,
            "completed_missions": 0,
        }
        self._load_index()

    def _index_path(self) -> Path:
        return self._base_dir / "_index.json"

    def _load_index(self):
        idx = self._index_path()
        if idx.exists():
            try:
                with open(idx, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for m in data.get("missions", []):
                    mission = LongHorizonMission(**m)
                    self._missions[mission.mission_id] = mission
                self._stats["active_missions"] = sum(
                    1 for m in self._missions.values() if m.status == "running"
                )
                self._stats["completed_missions"] = sum(
                    1 for m in self._missions.values() if m.status == "completed"
                )
            except Exception:
                logger.warning("except Exception suppressed", exc_info=True)

    def _save_index(self):
        with self._lock:
            data = {
                "missions": [
                    asdict(m) for m in self._missions.values()
                ]
            }
            with open(self._index_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def create_mission(self, description: str, steps: List[Dict] = None) -> str:
        mission_id = f"mission_{int(time.time())}_{len(self._missions)}"
        mission = LongHorizonMission(
            mission_id=mission_id,
            description=description,
            created_at=time.time(),
            updated_at=time.time(),
            status="pending",
            steps=steps or [],
            checkpoint_path=str(self._base_dir / f"{mission_id}.ckpt"),
        )
        with self._lock:
            self._missions[mission_id] = mission
            self._stats["active_missions"] += 1
        self._save_index()
        return mission_id

    def save_checkpoint(self, mission_id: str, data: Dict[str, Any]) -> bool:
        with self._lock:
            mission = self._missions.get(mission_id)
            if not mission:
                return False
            mission.updated_at = time.time()
            mission.status = "running"
            compressed = zlib.compress(pickle.dumps(data))
            with open(mission.checkpoint_path, "wb") as f:
                f.write(compressed)
            self._stats["total_checkpoints"] += 1
        self._save_index()
        return True

    def load_checkpoint(self, mission_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            mission = self._missions.get(mission_id)
            if not mission:
                return None
            ckpt = Path(mission.checkpoint_path)
            if not ckpt.exists():
                return None
            try:
                with open(ckpt, "rb") as f:
                    data = pickle.loads(zlib.decompress(f.read()))
                self._stats["total_restores"] += 1
                return data
            except Exception:
                return None

    def advance_step(self, mission_id: str, result: Dict[str, Any] = None) -> bool:
        with self._lock:
            mission = self._missions.get(mission_id)
            if not mission:
                return False
            if result:
                mission.results.append(result)
            mission.current_step += 1
            mission.updated_at = time.time()
            if mission.current_step >= len(mission.steps):
                mission.status = "completed"
                self._stats["active_missions"] -= 1
                self._stats["completed_missions"] += 1
        self._save_index()
        return True

    def get_mission(self, mission_id: str) -> Optional[LongHorizonMission]:
        with self._lock:
            m = self._missions.get(mission_id)
            if m:
                return LongHorizonMission(**asdict(m))
            return None

    def list_missions(self, status: str = None) -> List[Dict]:
        with self._lock:
            result = []
            for m in self._missions.values():
                if status and m.status != status:
                    continue
                result.append(asdict(m))
            return result

    def resume_mission(self, mission_id: str) -> Optional[Dict]:
        mission = self.get_mission(mission_id)
        if not mission or mission.status == "completed":
            return None
        data = self.load_checkpoint(mission_id)
        if data:
            return {
                "mission": asdict(mission),
                "saved_state": data,
            }
        return {"mission": asdict(mission), "saved_state": None}

    def add_context(self, mission_id: str, text: str):
        with self._lock:
            mission = self._missions.get(mission_id)
            if mission:
                mission.accumulated_context += f"\n{text[:2000]}"
                if len(mission.accumulated_context) > 50000:
                    mission.accumulated_context = mission.accumulated_context[-50000:]

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self._stats)


checkpoint_manager = CheckpointManager()