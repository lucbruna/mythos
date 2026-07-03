import time
import uuid
import threading
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class Mission:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    type: str = ""
    description: str = ""
    agent: str = ""
    status: str = "pending"
    priority: int = 5
    progress: float = 0.0
    dependencies: list = field(default_factory=list)
    sub_missions: list = field(default_factory=list)
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    max_retries: int = 2
    retry_count: int = 0
    metadata: dict = field(default_factory=dict)
    depth: int = 0

    @property
    def elapsed(self) -> float:
        if self.started_at:
            return time.time() - self.started_at
        return 0.0

    @property
    def is_complete(self) -> bool:
        return self.status in ("completed", "failed", "cancelled")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "type": self.type,
            "description": self.description[:100],
            "agent": self.agent,
            "status": self.status,
            "priority": self.priority,
            "progress": self.progress,
            "dependencies": self.dependencies,
            "sub_missions": self.sub_missions,
            "error": self.error,
            "elapsed": round(self.elapsed, 1),
            "depth": self.depth,
            "retry_count": self.retry_count,
        }


class MissionManager:
    def __init__(self) -> None:
        self.missions: dict[str, Mission] = {}
        self.max_depth = 5
        self.max_parallel = 3
        self._lock = threading.Lock()

    def create_mission(
        self,
        type: str,
        description: str,
        agent: str = "",
        priority: int = 5,
        parent_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Mission:
        depth = 0
        if parent_id and parent_id in self.missions:
            parent = self.missions[parent_id]
            depth = parent.depth + 1
            if depth > self.max_depth:
                raise ValueError(f"Depth exceeded: {depth} > {self.max_depth}")

        mission = Mission(
            type=type,
            description=description,
            agent=agent,
            priority=priority,
            parent_id=parent_id,
            metadata=metadata or {},
            depth=depth,
        )
        with self._lock:
            self.missions[mission.id] = mission
            if parent_id and parent_id in self.missions:
                self.missions[parent_id].sub_missions.append(mission.id)
        return mission

    def split_mission(
        self, parent_id: str, subtasks: list[dict]
    ) -> list[Mission]:
        children = []
        for i, subtask in enumerate(subtasks):
            child = self.create_mission(
                type=subtask.get("type", "subtask"),
                description=subtask.get("description", ""),
                agent=subtask.get("agent", ""),
                priority=subtask.get("priority", 5),
                parent_id=parent_id,
                metadata=subtask.get("metadata"),
            )
            children.append(child)
        return children

    def start_mission(self, mission_id: str) -> bool:
        with self._lock:
            mission = self.missions.get(mission_id)
            if not mission or mission.status != "pending":
                return False
            if not self._dependencies_met(mission):
                return False
            mission.status = "running"
            mission.started_at = time.time()
        return True

    def complete_mission(
        self, mission_id: str, result: Optional[dict] = None
    ) -> bool:
        with self._lock:
            mission = self.missions.get(mission_id)
            if not mission:
                return False
            mission.status = "completed"
            mission.progress = 1.0
            mission.completed_at = time.time()
            mission.result = result
        return True

    def fail_mission(self, mission_id: str, error: str) -> bool:
        with self._lock:
            mission = self.missions.get(mission_id)
            if not mission:
                return False
            if mission.retry_count < mission.max_retries:
                mission.retry_count += 1
                mission.status = "pending"
                mission.error = error
                return True
            mission.status = "failed"
            mission.completed_at = time.time()
            mission.error = error
        return True

    def get_ready_missions(self) -> list[Mission]:
        ready = []
        with self._lock:
            for mission in self.missions.values():
                if mission.status == "pending" and self._dependencies_met(mission):
                    ready.append(mission)
        ready.sort(key=lambda m: (-m.priority, m.created_at))
        return ready[:self.max_parallel]

    def _dependencies_met(self, mission: Mission) -> bool:
        for dep_id in mission.dependencies:
            dep = self.missions.get(dep_id)
            if not dep or dep.status != "completed":
                return False
        return True

    def get_mission_tree(self, root_id: Optional[str] = None) -> list[dict]:
        if root_id:
            roots = [self.missions.get(root_id)]
        else:
            roots = [m for m in self.missions.values() if m.parent_id is None]
        return [self._build_tree(m) for m in roots if m]

    def _build_tree(self, mission: Mission) -> dict:
        node = mission.to_dict()
        node["children"] = [
            self._build_tree(self.missions[cid])
            for cid in mission.sub_missions
            if cid in self.missions
        ]
        return node

    def get_stats(self) -> dict:
        with self._lock:
            total = len(self.missions)
            completed = sum(1 for m in self.missions.values() if m.status == "completed")
            failed = sum(1 for m in self.missions.values() if m.status == "failed")
            running = sum(1 for m in self.missions.values() if m.status == "running")
            pending = sum(1 for m in self.missions.values() if m.status == "pending")
        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "running": running,
            "pending": pending,
            "success_rate": f"{(completed / max(total, 1)) * 100:.0f}%",
        }


mission_manager = MissionManager()