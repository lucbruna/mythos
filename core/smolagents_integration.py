"""
MYTHOS AI - SmolAgents Integration
Code generation e tool calling com SmolAgents
"""

import logging
import os
from typing import Optional, Dict, List, Any

_logger = logging.getLogger(__name__)

try:
    from smolagents import CodeAgent, ToolCallingAgent, HfEngine
    SMOLAGENTS_AVAILABLE = True
except ImportError:
    SMOLAGENTS_AVAILABLE = False
    _logger.warning("SmolAgents not available")


# ═══ Custom Tools for SmolAgents ═══════════════════════════════

class PythonTool:
    def __init__(self):
        self.name = "python_interpreter"
        self.description = "Execute Python code and return the result"
        self.inputs = {
            "code": {
                "type": "string",
                "description": "Python code to execute",
            }
        }
        self.output_type = "string"

    def __call__(self, code: str) -> str:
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


class FileWriterTool:
    def __init__(self):
        self.name = "file_writer"
        self.description = "Write content to a file"
        self.inputs = {
            "filepath": {
                "type": "string",
                "description": "Path to the file",
            },
            "content": {
                "type": "string",
                "description": "Content to write",
            }
        }
        self.output_type = "string"

    def __call__(self, filepath: str, content: str) -> str:
        try:
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"File written successfully: {filepath}"
        except Exception as e:
            return f"Error writing file: {str(e)}"


class FileReaderTool:
    def __init__(self):
        self.name = "file_reader"
        self.description = "Read content from a file"
        self.inputs = {
            "filepath": {
                "type": "string",
                "description": "Path to the file",
            }
        }
        self.output_type = "string"

    def __call__(self, filepath: str) -> str:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"


class ShellTool:
    def __init__(self):
        self.name = "shell_executor"
        self.description = "Execute shell commands"
        self.inputs = {
            "command": {
                "type": "string",
                "description": "Shell command to execute",
            }
        }
        self.output_type = "string"

    def __call__(self, command: str) -> str:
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


class WebSearchTool:
    def __init__(self):
        self.name = "web_search"
        self.description = "Search the web for information"
        self.inputs = {
            "query": {
                "type": "string",
                "description": "Search query",
            }
        }
        self.output_type = "string"

    def __call__(self, query: str) -> str:
        try:
            import subprocess
            result = subprocess.run(
                ["python", "-c", f"from duckduckgo_search import DDGS; print(DDGS().text('{query}', max_results=3))"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return result.stdout or "No results found"
        except Exception as e:
            return f"Search error: {str(e)}"


# ═══ SmolAgents Manager ════════════════════════════════════════

class SmolAgentsManager:
    def __init__(self):
        self._tools = {}
        self._agents = {}
        self._init_tools()

    def _init_tools(self):
        if not SMOLAGENTS_AVAILABLE:
            return
        try:
            self._tools["python"] = PythonTool()
            self._tools["file_writer"] = FileWriterTool()
            self._tools["file_reader"] = FileReaderTool()
            self._tools["shell"] = ShellTool()
            self._tools["web_search"] = WebSearchTool()
            _logger.info("SmolAgents tools initialized: %s", list(self._tools.keys()))
        except Exception as e:
            _logger.warning("SmolAgents tools init failed: %s", e)

    def create_code_agent(self, model_id: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct") -> Any:
        if not SMOLAGENTS_AVAILABLE:
            return None
        try:
            engine = HfEngine(model_id)
            agent = CodeAgent(
                tools=list(self._tools.values()),
                model=engine,
                max_steps=10,
            )
            self._agents["code"] = agent
            return agent
        except Exception as e:
            _logger.warning("SmolAgents code agent creation failed: %s", e)
            return None

    def create_tool_agent(self, model_id: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct") -> Any:
        if not SMOLAGENTS_AVAILABLE:
            return None
        try:
            engine = HfEngine(model_id)
            agent = ToolCallingAgent(
                tools=list(self._tools.values()),
                model=engine,
                max_steps=10,
            )
            self._agents["tool"] = agent
            return agent
        except Exception as e:
            _logger.warning("SmolAgents tool agent creation failed: %s", e)
            return None

    def generate_code(self, task: str, agent_type: str = "code") -> dict:
        agent = self._agents.get(agent_type)
        if not agent:
            agent = self.create_code_agent()
        if not agent:
            return {"error": "SmolAgents not available"}
        try:
            result = agent.run(task)
            return {"result": str(result), "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}

    def execute_with_tools(self, task: str, tools: list = None) -> dict:
        agent = self.create_tool_agent()
        if not agent:
            return {"error": "SmolAgents not available"}
        try:
            if tools:
                for tool in tools:
                    agent.add_tool(tool)
            result = agent.run(task)
            return {"result": str(result), "success": True}
        except Exception as e:
            return {"error": str(e), "success": False}

    def get_agent(self, agent_type: str) -> Any:
        return self._agents.get(agent_type)

    def get_stats(self) -> dict:
        return {
            "available": SMOLAGENTS_AVAILABLE,
            "tools": list(self._tools.keys()),
            "agents": list(self._agents.keys()),
        }


# ═══ Singleton ══════════════════════════════════════════════════

smolagents_manager = SmolAgentsManager()
