"""
╔══════════════════════════════════════════════════════════════╗
║               MCP CLIENT - Model Context Protocol            ║
╚══════════════════════════════════════════════════════════════╝

Implementa o lado cliente do Model Context Protocol (MCP),
permitindo que o Mythos AI se conecte a servidores MCP para
acessar ferramentas e recursos externos.

MCP é o protocolo aberto usado por Claude/Fable 5 para:
- Ferramentas (tools) externas
- Recursos (arquivos, APIs, databases)
- Prompts (templates reutilizáveis)

Protocolo: JSON-RPC 2.0 sobre stdin/stdout ou TCP.
"""

import json
import logging
logger = logging.getLogger(__name__)
import os
import subprocess
import time
import threading
from typing import Optional, Callable
from dataclasses import dataclass, field

from core import config


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict
    server_name: str


@dataclass
class MCPResource:
    uri: str
    name: str
    description: str = ""
    mime_type: str = "text/plain"


@dataclass
class MCPServer:
    name: str
    command: str
    args: list = field(default_factory=list)
    env: dict = field(default_factory=dict)
    tools: list = field(default_factory=list)
    resources: list = field(default_factory=list)
    connected: bool = False
    process = None


class MCPClient:
    """Cliente MCP que gerencia conexões a servidores MCP.

    Cada servidor MCP expõe tools e resources que são integrados
    ao sistema de tools do Mythos AI.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._servers: dict[str, MCPServer] = {}
        self._tools_cache: list[MCPTool] = []
        self._resources_cache: list[MCPResource] = []
        self._stats = {
            "servers_connected": 0,
            "tools_discovered": 0,
            "resources_discovered": 0,
            "calls_made": 0,
            "errors": 0,
        }

    # ─── Server Management ────────────────────────────────────

    def add_server(
        self,
        name: str,
        command: str,
        args: list = None,
        env: dict = None,
        auto_connect: bool = True,
    ) -> MCPServer:
        """Registra um servidor MCP.

        Args:
            name: Nome único do servidor
            command: Comando para executar (ex: "npx", "python")
            args: Argumentos (ex: ["-m", "mcp-server-sqlite"])
            env: Variáveis de ambiente adicionais
            auto_connect: Se True, conecta imediatamente
        """
        server = MCPServer(
            name=name,
            command=command,
            args=args or [],
            env=env or {},
        )
        with self._lock:
            self._servers[name] = server
        if auto_connect:
            self.connect(name)
        return server

    def connect(self, name: str) -> bool:
        """Conecta a um servidor MCP registrado."""
        with self._lock:
            server = self._servers.get(name)
            if not server:
                return False
            if server.connected:
                return True

        try:
            # Start the MCP server process
            full_env = {**os.environ, **server.env}
            proc = subprocess.Popen(
                [server.command] + server.args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=full_env,
                text=True,
                cwd=config.WORKSPACE_DIR,
            )
            server.process = proc

            # Initialize with MCP protocol
            init_request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "mythos-ai",
                        "version": config.VERSION,
                    },
                },
            }

            self._send_request(proc, init_request)
            response = self._read_response(proc)

            if response and "result" in response:
                server.connected = True
                with self._lock:
                    self._stats["servers_connected"] += 1

                # Discover tools
                self._discover_tools(server)
                # Discover resources
                self._discover_resources(server)

                return True
            else:
                error = response.get("error", {}).get("message", "Unknown error")
                proc.terminate()
                server.connected = False
                return False

        except Exception as e:
            server.connected = False
            with self._lock:
                self._stats["errors"] += 1
            return False

    def disconnect(self, name: str):
        """Desconecta um servidor MCP."""
        with self._lock:
            server = self._servers.get(name)
            if not server:
                return
            if server.process:
                try:
                    server.process.terminate()
                    server.process.wait(timeout=5)
                except Exception:
                    server.process.kill()
            server.connected = False
            server.process = None

    def disconnect_all(self):
        """Desconecta todos os servidores."""
        with self._lock:
            names = list(self._servers.keys())
        for name in names:
            self.disconnect(name)

    # ─── Tool Discovery ───────────────────────────────────────

    def _discover_tools(self, server: MCPServer):
        """Descobre tools disponíveis no servidor."""
        if not server.process:
            return

        request = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {},
        }

        try:
            self._send_request(server.process, request)
            response = self._read_response(server.process)

            if response and "result" in response:
                tools = response["result"].get("tools", [])
                for t in tools:
                    tool = MCPTool(
                        name=t["name"],
                        description=t.get("description", ""),
                        input_schema=t.get("inputSchema", {}),
                        server_name=server.name,
                    )
                    server.tools.append(tool)
                    with self._lock:
                        self._tools_cache.append(tool)
                        self._stats["tools_discovered"] += 1
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    def _discover_resources(self, server: MCPServer):
        """Descobre resources disponíveis no servidor."""
        if not server.process:
            return

        request = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/list",
            "params": {},
        }

        try:
            self._send_request(server.process, request)
            response = self._read_response(server.process)

            if response and "result" in response:
                resources = response["result"].get("resources", [])
                for r in resources:
                    resource = MCPResource(
                        uri=r["uri"],
                        name=r.get("name", r["uri"]),
                        description=r.get("description", ""),
                        mime_type=r.get("mimeType", "text/plain"),
                    )
                    server.resources.append(resource)
                    with self._lock:
                        self._resources_cache.append(resource)
                        self._stats["resources_discovered"] += 1
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── Tool Execution ───────────────────────────────────────

    def call_tool(self, server_name: str, tool_name: str, arguments: dict) -> dict:
        """Chama uma tool em um servidor MCP."""
        with self._lock:
            server = self._servers.get(server_name)
            if not server or not server.connected or not server.process:
                return {"error": f"Servidor {server_name} não conectado"}

        request = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 100000,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        }

        try:
            self._send_request(server.process, request)
            response = self._read_response(server.process)

            with self._lock:
                self._stats["calls_made"] += 1

            if response and "result" in response:
                result = response["result"]
                content = result.get("content", [])
                is_error = result.get("isError", False)

                # Convert MCP content to text
                texts = []
                for c in content:
                    if c.get("type") == "text":
                        texts.append(c["text"])
                    elif c.get("type") == "resource":
                        texts.append(str(c.get("resource", {})))

                return {
                    "success": not is_error,
                    "output": "\n".join(texts),
                    "content": content,
                    "meta": result.get("meta", {}),
                }

            error = response.get("error", {}).get("message", "Erro desconhecido")
            return {"success": False, "error": error}

        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return {"success": False, "error": str(e)}

    def read_resource(self, server_name: str, uri: str) -> dict:
        """Lê um resource de um servidor MCP."""
        with self._lock:
            server = self._servers.get(server_name)
            if not server or not server.connected or not server.process:
                return {"error": f"Servidor {server_name} não conectado"}

        request = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 100000,
            "method": "resources/read",
            "params": {"uri": uri},
        }

        try:
            self._send_request(server.process, request)
            response = self._read_response(server.process)
            if response and "result" in response:
                contents = response["result"].get("contents", [])
                return {"success": True, "contents": contents}
            return {"success": False, "error": response.get("error", {})}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ─── MCP Protocol Helpers ────────────────────────────────

    def _send_request(self, proc, request: dict):
        """Envia requisição JSON-RPC para o processo."""
        if proc.stdin and not proc.stdin.closed:
            line = json.dumps(request) + "\n"
            proc.stdin.write(line)
            proc.stdin.flush()

    def _read_response(self, proc, timeout: float = 30.0) -> Optional[dict]:
        """Lê resposta JSON-RPC do processo."""
        import select

        if not proc.stdout or proc.stdout.closed:
            return None

        start = time.time()
        buffer = ""

        while time.time() - start < timeout:
            if hasattr(select, "select"):
                ready, _, _ = select.select([proc.stdout], [], [], 0.5)
                if ready:
                    line = proc.stdout.readline()
                    if line:
                        buffer = line.strip()
                        if buffer:
                            try:
                                return json.loads(buffer)
                            except json.JSONDecodeError:
                                continue
            else:
                # Windows fallback
                line = proc.stdout.readline()
                if line:
                    buffer = line.strip()
                    if buffer:
                        try:
                            return json.loads(buffer)
                        except json.JSONDecodeError:
                            continue
                else:
                    time.sleep(0.1)

        return None

    # ─── Integration ──────────────────────────────────────────

    def get_mcp_tools_schemas(self) -> list:
        """Retorna schemas de tools MCP no formato OpenAI-compatível."""
        schemas = []
        with self._lock:
            for tool in self._tools_cache:
                schemas.append({
                    "type": "function",
                    "function": {
                        "name": f"mcp_{tool.server_name}_{tool.name}",
                        "description": f"[MCP:{tool.server_name}] {tool.description}",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                k: v
                                for k, v in tool.input_schema.get("properties", {}).items()
                            },
                            "required": tool.input_schema.get("required", []),
                        },
                    },
                })
        return schemas

    def call_mcp_tool(self, full_name: str, arguments: dict) -> dict:
        """Chama uma tool MCP pelo nome completo (mcp_server_tool)."""
        if not full_name.startswith("mcp_"):
            return {"success": False, "error": "Not an MCP tool"}
        parts = full_name.split("_", 2)
        if len(parts) < 3:
            return {"success": False, "error": "Invalid MCP tool name"}
        server_name = parts[1]
        tool_name = parts[2]
        return self.call_tool(server_name, tool_name, arguments)

    def get_stats(self) -> dict:
        with self._lock:
            s = dict(self._stats)
            s["servers"] = {
                name: {
                    "connected": srv.connected,
                    "tools": len(srv.tools),
                    "resources": len(srv.resources),
                }
                for name, srv in self._servers.items()
            }
            return s

    def __del__(self):
        self.disconnect_all()


# ─── Global Singleton ─────────────────────────────────────────
mcp_client = MCPClient()