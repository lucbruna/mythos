"""
MYTHOS AI - CrewAI Pre-configured Agents
Agentes CrewAI prontos para uso: Coder, Researcher, DevOps, Writer, Architect
"""

import logging
from typing import Optional, Dict, List, Any

_logger = logging.getLogger(__name__)

try:
    from crewai import Agent, Task, Crew, Process
    from crewai.tools import BaseTool
    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False
    BaseTool = object  # fallback para permitir import sem CrewAI
    _logger.warning("CrewAI not available")


# ═══ Custom Tools for CrewAI Agents ════════════════════════════

class PythonExecutorTool(BaseTool):
    name: str = "python_executor"
    description: str = "Execute Python code and return the output"

    def _run(self, code: str) -> str:
        try:
            import subprocess
            result = subprocess.run(
                ["python", "-c", code],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                return result.stdout or "Code executed successfully (no output)"
            return f"Error: {result.stderr}"
        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out (30s limit)"
        except Exception as e:
            return f"Error: {str(e)}"


class FileWriterTool(BaseTool):
    name: str = "file_writer"
    description: str = "Write content to a file"

    def _run(self, filepath: str, content: str) -> str:
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"File written successfully: {filepath}"
        except Exception as e:
            return f"Error writing file: {str(e)}"


class FileReaderTool(BaseTool):
    name: str = "file_reader"
    description: str = "Read content from a file"

    def _run(self, filepath: str) -> str:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"


class ShellExecutorTool(BaseTool):
    name: str = "shell_executor"
    description: str = "Execute shell commands"

    def _run(self, command: str) -> str:
        try:
            import subprocess
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = result.stdout + result.stderr
            return output or "Command executed (no output)"
        except subprocess.TimeoutExpired:
            return "Error: Command timed out (30s limit)"
        except Exception as e:
            return f"Error: {str(e)}"


# ═══ Pre-configured Agents ═════════════════════════════════════

class CrewAIAgents:
    def __init__(self):
        self._tools = {}
        self._agents = {}
        self._init_tools()

    def _init_tools(self):
        if not CREWAI_AVAILABLE:
            return
        try:
            self._tools["python"] = PythonExecutorTool()
            self._tools["file_writer"] = FileWriterTool()
            self._tools["file_reader"] = FileReaderTool()
            self._tools["shell"] = ShellExecutorTool()
            _logger.info("CrewAI tools initialized: %s", list(self._tools.keys()))
        except Exception as e:
            _logger.warning("CrewAI tools init failed: %s", e)

    def create_coder_agent(self, language: str = "python") -> Any:
        if not CREWAI_AVAILABLE:
            return None
        try:
            agent = Agent(
                role=f"Senior {language.title()} Developer",
                goal=f"Write high-quality, production-ready {language} code",
                backstory=f"""Expert {language} developer with 10+ years experience.
                Specializes in clean code, design patterns, and best practices.
                Always writes tested, documented code.""",
                tools=[self._tools["python"], self._tools["file_writer"], self._tools["file_reader"]],
                verbose=True,
                allow_delegation=False,
                max_iter=5,
            )
            self._agents["coder"] = agent
            return agent
        except Exception as e:
            _logger.warning("CrewAI coder agent failed: %s", e)
            return None

    def create_researcher_agent(self) -> Any:
        if not CREWAI_AVAILABLE:
            return None
        try:
            agent = Agent(
                role="Senior Research Analyst",
                goal="Research and analyze topics thoroughly, providing accurate and up-to-date information",
                backstory="""Expert researcher with deep knowledge across multiple domains.
                Specializes in finding reliable sources, analyzing data, and synthesizing information.
                Always provides well-sourced, factual analysis.""",
                tools=[self._tools["shell"]],
                verbose=True,
                allow_delegation=False,
                max_iter=5,
            )
            self._agents["researcher"] = agent
            return agent
        except Exception as e:
            _logger.warning("CrewAI researcher agent failed: %s", e)
            return None

    def create_devops_agent(self) -> Any:
        if not CREWAI_AVAILABLE:
            return None
        try:
            agent = Agent(
                role="Senior DevOps Engineer",
                goal="Manage infrastructure, CI/CD pipelines, Docker, Kubernetes, and deployment",
                backstory="""Expert DevOps engineer with deep knowledge of cloud infrastructure,
                containerization, orchestration, and automation. Specializes in Docker, Kubernetes,
                GitHub Actions, and cloud platforms (AWS, GCP, Azure).""",
                tools=[self._tools["shell"], self._tools["file_writer"], self._tools["file_reader"]],
                verbose=True,
                allow_delegation=False,
                max_iter=5,
            )
            self._agents["devops"] = agent
            return agent
        except Exception as e:
            _logger.warning("CrewAI devops agent failed: %s", e)
            return None

    def create_writer_agent(self) -> Any:
        if not CREWAI_AVAILABLE:
            return None
        try:
            agent = Agent(
                role="Technical Writer",
                goal="Create clear, comprehensive documentation and technical content",
                backstory="""Expert technical writer with experience in API docs, README files,
                tutorials, and technical articles. Specializes in clear, concise writing
                that developers can easily understand and follow.""",
                tools=[self._tools["file_writer"], self._tools["file_reader"]],
                verbose=True,
                allow_delegation=False,
                max_iter=5,
            )
            self._agents["writer"] = agent
            return agent
        except Exception as e:
            _logger.warning("CrewAI writer agent failed: %s", e)
            return None

    def create_architect_agent(self) -> Any:
        if not CREWAI_AVAILABLE:
            return None
        try:
            agent = Agent(
                role="Software Architect",
                goal="Design scalable, maintainable software architectures and system designs",
                backstory="""Expert software architect with deep knowledge of design patterns,
                microservices, event-driven architecture, and system design. Specializes in
                creating scalable, maintainable, and well-documented architectures.""",
                tools=[self._tools["file_writer"], self._tools["file_reader"]],
                verbose=True,
                allow_delegation=False,
                max_iter=5,
            )
            self._agents["architect"] = agent
            return agent
        except Exception as e:
            _logger.warning("CrewAI architect agent failed: %s", e)
            return None

    def create_qa_agent(self) -> Any:
        if not CREWAI_AVAILABLE:
            return None
        try:
            agent = Agent(
                role="QA Engineer",
                goal="Write comprehensive tests and ensure code quality",
                backstory="""Expert QA engineer with deep knowledge of testing frameworks,
                test-driven development, and code quality. Specializes in unit tests,
                integration tests, and end-to-end testing.""",
                tools=[self._tools["python"], self._tools["shell"], self._tools["file_writer"]],
                verbose=True,
                allow_delegation=False,
                max_iter=5,
            )
            self._agents["qa"] = agent
            return agent
        except Exception as e:
            _logger.warning("CrewAI qa agent failed: %s", e)
            return None

    def get_agent(self, role: str) -> Any:
        return self._agents.get(role)

    def get_all_agents(self) -> Dict[str, Any]:
        return self._agents.copy()

    def create_crew(self, agents: List[Any], task_description: str,
                    process: str = "sequential") -> Any:
        if not CREWAI_AVAILABLE or not agents:
            return None
        try:
            tasks = []
            for agent in agents:
                task = Task(
                    description=f"Based on your role as {agent.role}, complete this task: {task_description}",
                    agent=agent,
                    expected_output="Detailed result based on your expertise",
                )
                tasks.append(task)

            proc = Process.sequential if process == "sequential" else Process.hierarchical
            crew = Crew(agents=agents, tasks=tasks, process=proc, verbose=True)
            return crew
        except Exception as e:
            _logger.warning("CrewAI crew creation failed: %s", e)
            return None

    def execute_crew(self, crew: Any, inputs: dict = None) -> str:
        if not crew:
            return "Crew not available"
        try:
            result = crew.kickoff(inputs=inputs or {})
            return str(result)
        except Exception as e:
            _logger.warning("CrewAI crew execution failed: %s", e)
            return f"Error: {e}"

    def get_stats(self) -> dict:
        return {
            "available": CREWAI_AVAILABLE,
            "tools": list(self._tools.keys()),
            "agents": list(self._agents.keys()),
        }


# ═══ Singleton ══════════════════════════════════════════════════

crewai_agents = CrewAIAgents()
