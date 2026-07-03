import json
import time
from typing import Optional

from core import config
from agents.base_agent import BaseAgent
from core.mission_manager import mission_manager
from core.message_bus import agent_bus, AgentMessage
from tools.tools import call_tool


class ProjectManagerAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            name="ProjectManager",
            role="Gerente de Projetos",
            description="Coordena projetos complexos, gerencia missões, aloca recursos e monitora progresso"
        )
        self.capabilities = [
            "project_management", "mission_planning", "resource_allocation",
            "progress_tracking", "risk_assessment", "reporting",
            "recursive_delegation", "quality_control"
        ]
        self.active_projects = {}
        self.project_id_counter = 0

    def execute_task(self, task: dict) -> dict:
        task_type = task.get("type", "")
        description = task.get("description", "")
        params = task.get("params", {})

        if task_type == "project_management":
            return self._manage_project(description, params)
        elif task_type == "mission_planning":
            return self._plan_mission(description, params)
        elif task_type == "recursive_delegation":
            return self._recursive_delegate(description, params)
        elif task_type == "progress":
            return self._get_progress(params.get("project_id", ""))
        elif task_type == "analyze":
            return {"success": True, "capabilities": self.capabilities}
        else:
            return self._manage_project(description, params)

    def _manage_project(self, description: str, params: dict) -> dict:
        project_id = f"proj_{int(time.time())}_{self.project_id_counter}"
        self.project_id_counter += 1

        root = mission_manager.create_mission(
            type="project",
            description=description,
            agent=self.name,
            priority=params.get("priority", 5),
            metadata={"project_id": project_id, **params},
        )

        self.active_projects[project_id] = {
            "id": project_id,
            "root_mission_id": root.id,
            "description": description,
            "status": "planning",
            "created_at": time.time(),
        }

        if self.on_status:
            self.on_status(f"Projeto criado: {project_id}")

        subtasks = params.get("subtasks", [])
        if subtasks:
            children = mission_manager.split_mission(root.id, subtasks)
            for child in children:
                mission_manager.start_mission(child.id)
                result = self._execute_mission(child)
                if result.get("success"):
                    mission_manager.complete_mission(child.id, result)
                else:
                    mission_manager.fail_mission(
                        child.id, result.get("error", "unknown error")
                    )

            mission_manager.complete_mission(root.id, {
                "project_id": project_id,
                "children_completed": sum(
                    1 for c in children
                    if mission_manager.missions.get(c.id)
                    and mission_manager.missions[c.id].status == "completed"
                ),
                "children_total": len(children),
            })

        return {
            "success": True,
            "project_id": project_id,
            "mission_id": root.id,
            "stats": mission_manager.get_stats(),
        }

    def _plan_mission(self, description: str, params: dict) -> dict:
        agent_name = params.get("agent", "")
        mission = mission_manager.create_mission(
            type=params.get("type", "task"),
            description=description,
            agent=agent_name,
            priority=params.get("priority", 5),
        )
        return {
            "success": True,
            "mission_id": mission.id,
            "status": mission.status,
        }

    def _recursive_delegate(self, description: str, params: dict) -> dict:
        depth = params.get("depth", 0)
        max_depth = params.get("max_depth", 3)
        task_type = params.get("type", "general")

        if depth >= max_depth:
            return {
                "success": True,
                "result": "max_depth_reached",
                "depth": depth,
                "description": description,
            }

        best_agent = self._find_agent(task_type)
        if not best_agent:
            return {"success": False, "error": "no_agent_available", "depth": depth}

        sub_params = dict(params)
        sub_params["depth"] = depth + 1

        if depth + 1 < max_depth and task_type in self.capabilities:
            sub_params["subtasks"] = self._generate_subtasks(description, task_type, depth)

        msg = AgentMessage(
            sender=self.name,
            recipient=best_agent,
            action="execute_task",
            payload={
                "type": task_type,
                "description": description,
                "params": sub_params,
                "recursive": True,
                "depth": depth + 1,
            },
        )
        response = agent_bus.send(msg)

        return {
            "success": bool(response and not response.payload.get("error")),
            "agent": best_agent,
            "depth": depth + 1,
            "result": response.payload if response else None,
        }

    def _find_agent(self, task_type: str) -> Optional[str]:
        from agents import (
            OrchestratorAgent, CoderAgent, CreatorAgent,
            ClonerAgent, LearnerAgent, WebScraperAgent
        )
        task_map = {
            "coding": "Codificador",
            "creative": "Criador",
            "cloning": "Clonador",
            "research": "WebScraper",
            "learning": "Aprendiz",
            "planning": "Criador",
            "website": "Criador",
            "plugin": "Codificador",
        }
        return task_map.get(task_type)

    def _generate_subtasks(self, description: str, task_type: str, depth: int) -> list:
        base = [{"type": task_type, "description": f"{description} (subtask 1)", "agent": self._find_agent(task_type) or self.name}]
        if task_type == "website":
            base.append({"type": "creative", "description": f"Design visual para: {description}", "agent": "Criador"})
        elif task_type == "research":
            base.append({"type": "learning", "description": f"Compilar aprendizado sobre: {description}", "agent": "Aprendiz"})
        return base

    def _execute_mission(self, mission) -> dict:
        agent_name = mission.agent or self._find_agent(mission.type)
        if not agent_name:
            return {"success": False, "error": "no_agent_for_mission"}

        msg = AgentMessage(
            sender=self.name,
            recipient=agent_name,
            action="execute_task",
            payload={
                "type": mission.type,
                "description": mission.description,
                "mission_id": mission.id,
            },
        )
        response = agent_bus.send(msg)
        if response and response.msg_type != "error":
            return {"success": True, "result": response.payload}
        return {
            "success": False,
            "error": response.payload.get("error", "unknown") if response else "no_response",
        }

    def _get_progress(self, project_id: str) -> dict:
        project = self.active_projects.get(project_id)
        if not project:
            return {"success": False, "error": "project_not_found"}
        tree = mission_manager.get_mission_tree(project.get("root_mission_id"))
        stats = mission_manager.get_stats()
        return {
            "success": True,
            "project": project,
            "tree": tree,
            "stats": stats,
        }