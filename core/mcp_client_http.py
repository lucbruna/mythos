"""
╔══════════════════════════════════════════════════════════════╗
║        MCP CLIENT HTTP - Remote MCP Server Connection        ║
╚══════════════════════════════════════════════════════════════╝

Cliente MCP para conectar a servidores MCP externos via HTTP.

Enquanto o MCPClient padrão conecta via subprocess (stdin/stdout),
este cliente conecta via HTTP para servidores MCP remotos:
- Servidores MCP rodando em Docker/containers
- Servidores MCP em outras máquinas na rede
- Serviços MCP cloud (ex: MCP Hub, Smithery, etc.)

MCP sobre HTTP é o padrão emergente para agent-to-agent
comunicação em 2026 (Fable 5-style).

Protocolo: MCP JSON-RPC 2.0 sobre HTTP POST
Endpoint padrão: http://host:port/mcp/v1
"""

import json
import time
import threading
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

logger = logging.getLogger("mcp_http")


@dataclass
class HTTPServerConfig:
    name: str
    host: str
    port: int
    path: str = "/mcp/v1"
    api_key: str = ""
    timeout: float = 30.0
    max_retries: int = 2

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}{self.path}"


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict
    server_name: str
    available: bool = True


@dataclass
class MCPResource:
    uri: str
    name: str
    description: str = ""
    mime_type: str = "text/plain"


class MCPClientHTTP:
    """
    Cliente MCP sobre HTTP para conectar a servidores MCP remotos.

    Uso:
        client = MCPClientHTTP()
        client.connect("my-server", "192.168.1.100", 8080)
        tools = client.list_tools("my-server")
        result = client.call_tool("my-server", "my-tool", {"param": "value"})
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._servers: Dict[str, HTTPServerConfig] = {}
        self._server_health: Dict[str, bool] = {}
        self._tools_cache: Dict[str, List[MCPTool]] = {}
        self._resources_cache: Dict[str, List[MCPResource]] = {}
        self._stats = {
            "servers_registered": 0,
            "servers_online": 0,
            "tools_discovered": 0,
            "calls_made": 0,
            "errors": 0,
        }

    # ─── Server Management ────────────────────────────────────

    def connect(self, name: str, host: str, port: int,
                path: str = "/mcp/v1", api_key: str = "",
                timeout: float = 30.0) -> bool:
        """
        Connect to a remote MCP server via HTTP.

        Args:
            name: Unique server name
            host: Server hostname or IP
            port: Server port
            path: API path (default: /mcp/v1)
            api_key: Optional API key
            timeout: Request timeout in seconds

        Returns:
            True if server is reachable and responds to /health
        """
        config = HTTPServerConfig(
            name=name,
            host=host,
            port=port,
            path=path,
            api_key=api_key,
            timeout=timeout,
        )

        with self._lock:
            self._servers[name] = config
            self._stats["servers_registered"] += 1

        # Test connection and discover capabilities
        healthy = self._check_health(config)
        with self._lock:
            self._server_health[name] = healthy
            if healthy:
                self._stats["servers_online"] += 1

        if healthy:
            self._discover_tools(config)
            self._discover_resources(config)
            logger.info("[MCP-HTTP] Connected to %s at %s (tools: %d, resources: %d)",
                        name, config.url, len(self._tools_cache.get(name, [])),
                        len(self._resources_cache.get(name, [])))

        return healthy

    def disconnect(self, name: str):
        """Remove a registered server."""
        with self._lock:
            self._servers.pop(name, None)
            was_healthy = self._server_health.pop(name, False)
            self._tools_cache.pop(name, None)
            self._resources_cache.pop(name, None)
            if was_healthy:
                self._stats["servers_online"] -= 1

    def disconnect_all(self):
        """Remove all registered servers."""
        with self._lock:
            self._servers.clear()
            self._server_health.clear()
            self._tools_cache.clear()
            self._resources_cache.clear()
            self._stats["servers_online"] = 0

    def is_healthy(self, name: str) -> bool:
        """Check if a server is healthy."""
        with self._lock:
            return self._server_health.get(name, False)

    def refresh_server(self, name: str) -> bool:
        """Re-check server health and rediscover tools."""
        with self._lock:
            config = self._servers.get(name)
            if not config:
                return False

        healthy = self._check_health(config)
        with self._lock:
            self._server_health[name] = healthy

        if healthy:
            self._discover_tools(config)
            self._discover_resources(config)
        return healthy

    # ─── Health Check ─────────────────────────────────────────

    def _check_health(self, config: HTTPServerConfig) -> bool:
        """Check if a remote MCP server is healthy via MCP initialize method.
        Tries JSON-RPC initialize first, then falls back to GET /health.
        """
        try:
            import requests
            # Try MCP initialize (JSON-RPC POST) - standard MCP over HTTP
            payload = {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "mythos-ai", "version": "1.0.0"},
                },
            }
            headers = {"Content-Type": "application/json"}
            resp = requests.post(
                config.url,
                headers=headers,
                json=payload,
                timeout=3,
            )
            if resp.status_code == 200 and "result" in resp.json():
                return True
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

        # Fallback: try GET /health (some servers expose it)
        try:
            import requests
            resp = requests.get(
                f"http://{config.host}:{config.port}/health",
                timeout=2,
            )
            return resp.status_code == 200
        except Exception:
            return False

    # ─── Discovery ────────────────────────────────────────────

    def _discover_tools(self, config: HTTPServerConfig):
        """Discover available tools from a remote MCP server."""
        try:
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            }
            response = self._rpc_call(config, payload)
            if response and "result" in response:
                tools = response["result"].get("tools", [])
                discovered = []
                for t in tools:
                    tool = MCPTool(
                        name=t["name"],
                        description=t.get("description", ""),
                        input_schema=t.get("inputSchema", {}),
                        server_name=config.name,
                    )
                    discovered.append(tool)

                with self._lock:
                    self._tools_cache[config.name] = discovered
                    self._stats["tools_discovered"] += len(discovered)
        except Exception as e:
            logger.warning("[MCP-HTTP] Failed to discover tools from %s: %s",
                          config.name, e)

    def _discover_resources(self, config: HTTPServerConfig):
        """Discover available resources from a remote MCP server."""
        try:
            payload = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/list",
                "params": {},
            }
            response = self._rpc_call(config, payload)
            if response and "result" in response:
                resources = response["result"].get("resources", [])
                discovered = []
                for r in resources:
                    resource = MCPResource(
                        uri=r["uri"],
                        name=r.get("name", r["uri"]),
                        description=r.get("description", ""),
                        mime_type=r.get("mimeType", "text/plain"),
                    )
                    discovered.append(resource)

                with self._lock:
                    self._resources_cache[config.name] = discovered
        except Exception:
            logger.warning("except Exception suppressed", exc_info=True)

    # ─── Tool Execution ───────────────────────────────────────

    def call_tool(self, server_name: str, tool_name: str,
                  arguments: dict) -> Dict:
        """
        Call a tool on a remote MCP server via HTTP JSON-RPC.

        Args:
            server_name: Registered server name
            tool_name: Tool name to call
            arguments: Tool arguments

        Returns:
            Dict with 'success', 'output', and optional 'error'
        """
        with self._lock:
            config = self._servers.get(server_name)
            if not config:
                return {"success": False, "error": f"Server '{server_name}' not found"}
            if not self._server_health.get(server_name, False):
                return {"success": False, "error": f"Server '{server_name}' is offline"}

        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 100000,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
            },
        }

        try:
            response = self._rpc_call(config, payload)
            if response and "result" in response:
                result = response["result"]
                content = result.get("content", [])
                is_error = result.get("isError", False)

                texts = []
                for c in content:
                    if c.get("type") == "text":
                        texts.append(c["text"])
                    elif c.get("type") == "resource":
                        texts.append(str(c.get("resource", {})))

                with self._lock:
                    self._stats["calls_made"] += 1

                return {
                    "success": not is_error,
                    "output": "\n".join(texts),
                    "content": content,
                    "meta": result.get("meta", {}),
                }

            error = response.get("error", {}).get("message", "Unknown error")
            with self._lock:
                self._stats["errors"] += 1
            return {"success": False, "error": error}

        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            logger.warning("[MCP-HTTP] Error calling %s/%s: %s",
                          server_name, tool_name, e)
            return {"success": False, "error": str(e)}

    def read_resource(self, server_name: str, uri: str) -> Dict:
        """Read a resource from a remote MCP server."""
        with self._lock:
            config = self._servers.get(server_name)
            if not config:
                return {"success": False, "error": f"Server '{server_name}' not found"}

        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 100000,
            "method": "resources/read",
            "params": {"uri": uri},
        }

        try:
            response = self._rpc_call(config, payload)
            if response and "result" in response:
                contents = response["result"].get("contents", [])
                return {"success": True, "contents": contents}
            return {"success": False, "error": response.get("error", {})}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ─── RPC Call ─────────────────────────────────────────────

    def _rpc_call(self, config: HTTPServerConfig, payload: dict) -> Optional[dict]:
        """
        Make a JSON-RPC call to a remote MCP server via HTTP POST.
        Retries on failure up to config.max_retries times.
        """
        import requests

        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"

        last_error = None
        for attempt in range(config.max_retries + 1):
            try:
                resp = requests.post(
                    config.url,
                    headers=headers,
                    json=payload,
                    timeout=config.timeout,
                )
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.Timeout as e:
                last_error = f"Timeout: {e}"
                if attempt < config.max_retries:
                    time.sleep(1 * (attempt + 1))
            except requests.exceptions.ConnectionError as e:
                last_error = f"Connection error: {e}"
                if attempt < config.max_retries:
                    time.sleep(2)
            except requests.exceptions.HTTPError as e:
                last_error = f"HTTP {resp.status_code}: {e}"
                break  # Don't retry on HTTP errors
            except Exception as e:
                last_error = str(e)
                break

        logger.warning("[MCP-HTTP] RPC call failed after %d retries: %s",
                      config.max_retries, last_error)
        return None

    # ─── Query ────────────────────────────────────────────────

    def list_tools(self, server_name: str = None) -> List[MCPTool]:
        """List all discovered tools, optionally filtered by server."""
        with self._lock:
            if server_name:
                return list(self._tools_cache.get(server_name, []))
            all_tools = []
            for tools in self._tools_cache.values():
                all_tools.extend(tools)
            return all_tools

    def list_resources(self, server_name: str = None) -> List[MCPResource]:
        """List all discovered resources, optionally filtered by server."""
        with self._lock:
            if server_name:
                return list(self._resources_cache.get(server_name, []))
            all_resources = []
            for resources in self._resources_cache.values():
                all_resources.extend(resources)
            return all_resources

    def list_servers(self) -> List[Dict]:
        """List all registered servers with their health status."""
        with self._lock:
            return [
                {
                    "name": name,
                    "url": srv.url,
                    "healthy": self._server_health.get(name, False),
                    "tools": len(self._tools_cache.get(name, [])),
                    "resources": len(self._resources_cache.get(name, [])),
                }
                for name, srv in self._servers.items()
            ]

    def find_tool(self, tool_name: str) -> Optional[MCPTool]:
        """Find a tool by name across all servers."""
        with self._lock:
            for tools in self._tools_cache.values():
                for tool in tools:
                    if tool.name == tool_name:
                        return tool
        return None

    # ─── OpenAI-Compatible Schema ─────────────────────────────

    def get_openai_tools_schema(self) -> List[Dict]:
        """
        Convert MCP tools to OpenAI-compatible function calling schema.
        Used to inject MCP tools into the LLM's tool calls.
        """
        schemas = []
        with self._lock:
            for server_name, tools in self._tools_cache.items():
                for tool in tools:
                    schemas.append({
                        "type": "function",
                        "function": {
                            "name": f"mcp_{server_name}_{tool.name}",
                            "description": f"[MCP:{server_name}] {tool.description}",
                            "parameters": tool.input_schema or {"type": "object", "properties": {}},
                        },
                    })
        return schemas

    # ─── Stats ────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                **self._stats,
                "servers": {
                    name: {
                        "url": srv.url,
                        "healthy": self._server_health.get(name, False),
                        "tools": len(self._tools_cache.get(name, [])),
                        "resources": len(self._resources_cache.get(name, [])),
                    }
                    for name, srv in self._servers.items()
                },
            }

    def discovery_doc(self) -> Dict:
        """
        Generate MCP discovery document for this client.
        Lists all connected servers and their capabilities.
        """
        with self._lock:
            return {
                "protocol": "mcp-v1",
                "client": "Mythos AI MCP HTTP Client",
                "servers": [
                    {
                        "name": name,
                        "url": srv.url,
                        "healthy": self._server_health.get(name, False),
                        "tools": [
                            {"name": t.name, "description": t.description}
                            for t in self._tools_cache.get(name, [])
                        ],
                        "resources": [
                            {"uri": r.uri, "name": r.name}
                            for r in self._resources_cache.get(name, [])
                        ],
                    }
                    for name, srv in self._servers.items()
                ],
            }


# ─── Singleton ───────────────────────────────────────────────

mcp_http_client = MCPClientHTTP()