"""
╔══════════════════════════════════════════════════════════════╗
║              MCP SERVER - Model Context Protocol             ║
╚══════════════════════════════════════════════════════════════╝

Implementa o lado SERVIDOR do MCP, permitindo que o Mythos AI
EXPONHA suas próprias ferramentas e recursos para outros agentes.

MCP Server capabilities:
- Tools: Functions that agents can call
- Resources: Read-only data sources (files, APIs, databases)
- Prompts: Reusable prompt templates
- Sampling: Request LLM completions from the client
"""

import json
import os
import time
import uuid
import logging
import threading
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from core import config

logger = logging.getLogger("mcp_server")


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable
    category: str = "general"


@dataclass
class MCPResource:
    uri: str
    name: str
    description: str = ""
    mime_type: str = "text/plain"
    handler: Optional[Callable] = None


@dataclass
class MCPPrompt:
    name: str
    description: str
    arguments: List[Dict[str, Any]] = field(default_factory=list)
    handler: Optional[Callable] = None


@dataclass
class MCPClient:
    """Connected MCP client information."""
    client_id: str
    name: str
    version: str
    capabilities: Dict[str, Any] = field(default_factory=dict)
    connected_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)


class MCPServer:
    """
    Servidor MCP que expõe ferramentas, recursos e prompts do Mythos AI.
    
    Suporta transportes:
    - stdio (subprocess communication)
    - HTTP/SSE (remote connections)
    - WebSocket (real-time)
    
    Uso:
        server = MCPServer()
        server.register_tool("read_file", read_file_handler, schema)
        server.register_resource("file://{path}", read_resource_handler)
        server.start_http(port=8080)
    """

    def __init__(self, name: str = "mythos-ai", version: str = config.VERSION) -> None:
        self.name = name
        self.version = version
        self._lock = threading.Lock()
        
        # Registered capabilities
        self._tools: Dict[str, MCPTool] = {}
        self._resources: Dict[str, MCPResource] = {}
        self._prompts: Dict[str, MCPPrompt] = {}
        
        # Connected clients
        self._clients: Dict[str, MCPClient] = {}
        
        # Server state
        self._http_server: Optional[HTTPServer] = None
        self._running = False
        self._executor = ThreadPoolExecutor(max_workers=config.MCP_SERVER_MAX_AGENTS)
        
        # Stats
        self._stats = {
            "tools_called": 0,
            "resources_read": 0,
            "prompts_used": 0,
            "clients_connected": 0,
            "errors": 0,
        }
        
        # Register built-in Mythos AI tools
        self._register_builtin_tools()

    # ─── Tool Registration ───────────────────────────────────────

    def register_tool(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        input_schema: Dict = None,
        category: str = "general"
    ) -> MCPTool:
        """Registra uma ferramenta que clientes MCP podem chamar."""
        schema = input_schema or {
            "type": "object",
            "properties": {},
            "required": []
        }
        
        tool = MCPTool(
            name=name,
            description=description,
            input_schema=schema,
            handler=handler,
            category=category,
        )
        
        with self._lock:
            self._tools[name] = tool
        
        logger.info(f"[MCP Server] Registered tool: {name}")
        return tool

    def unregister_tool(self, name: str) -> bool:
        with self._lock:
            if name in self._tools:
                del self._tools[name]
                return True
        return False

    def get_tool(self, name: str) -> Optional[MCPTool]:
        with self._lock:
            return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema,
                }
                for t in self._tools.values()
            ]

    # ─── Resource Registration ──────────────────────────────────

    def register_resource(
        self,
        uri_template: str,
        name: str,
        description: str = "",
        mime_type: str = "text/plain",
        handler: Optional[Callable] = None
    ) -> MCPResource:
        """Registra um recurso que clientes podem ler."""
        resource = MCPResource(
            uri=uri_template,
            name=name,
            description=description,
            mime_type=mime_type,
            handler=handler,
        )
        
        with self._lock:
            self._resources[uri_template] = resource
        
        logger.info(f"[MCP Server] Registered resource: {uri_template}")
        return resource

    def list_resources(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "uri": r.uri,
                    "name": r.name,
                    "description": r.description,
                    "mimeType": r.mime_type,
                }
                for r in self._resources.values()
            ]

    # ─── Prompt Registration ────────────────────────────────────

    def register_prompt(
        self,
        name: str,
        description: str,
        arguments: List[Dict[str, Any]] = None,
        handler: Optional[Callable] = None
    ) -> MCPPrompt:
        """Registra um template de prompt reutilizável."""
        prompt = MCPPrompt(
            name=name,
            description=description,
            arguments=arguments or [],
            handler=handler,
        )
        
        with self._lock:
            self._prompts[name] = prompt
        
        logger.info(f"[MCP Server] Registered prompt: {name}")
        return prompt

    def list_prompts(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "name": p.name,
                    "description": p.description,
                    "arguments": p.arguments,
                }
                for p in self._prompts.values()
            ]

    def get_prompt(self, name: str, arguments: Dict = None) -> Dict:
        with self._lock:
            prompt = self._prompts.get(name)
            if not prompt:
                return {"error": f"Prompt '{name}' not found"}
            
            if prompt.handler:
                try:
                    content = prompt.handler(arguments or {})
                    return {
                        "description": prompt.description,
                        "messages": [
                            {"role": "user", "content": content}
                        ]
                    }
                except Exception as e:
                    return {"error": str(e)}
            
            return {
                "description": prompt.description,
                "messages": [
                    {"role": "user", "content": f"Prompt template: {name}"}
                ]
            }

    # ─── Client Management ──────────────────────────────────────

    def register_client(self, client_info: Dict) -> str:
        client_id = str(uuid.uuid4())[:8]
        client = MCPClient(
            client_id=client_id,
            name=client_info.get("name", "unknown"),
            version=client_info.get("version", "1.0.0"),
            capabilities=client_info.get("capabilities", {}),
        )
        
        with self._lock:
            self._clients[client_id] = client
            self._stats["clients_connected"] = len(self._clients)
        
        logger.info(f"[MCP Server] Client connected: {client.name} ({client_id})")
        return client_id

    def unregister_client(self, client_id: str):
        with self._lock:
            self._clients.pop(client_id, None)
            self._stats["clients_connected"] = len(self._clients)

    def update_client_activity(self, client_id: str):
        with self._lock:
            if client_id in self._clients:
                self._clients[client_id].last_activity = time.time()

    # ─── Request Handling ───────────────────────────────────────

    def handle_initialize(self, request_id: Any, params: Dict) -> Dict:
        """Handle MCP initialize request."""
        client_id = self.register_client(params.get("clientInfo", {}))
        
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {
                    "tools": {"listChanged": True},
                    "resources": {"subscribe": True, "listChanged": True},
                    "prompts": {"listChanged": True},
                    "logging": {},
                },
                "serverInfo": {
                    "name": self.name,
                    "version": self.version,
                },
                "clientId": client_id,
            }
        }

    def handle_tools_list(self, request_id: Any) -> Dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": self.list_tools()}
        }

    def handle_tools_call(self, request_id: Any, params: Dict) -> Dict:
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        
        tool = self.get_tool(tool_name)
        if not tool:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Tool '{tool_name}' not found"}
            }
        
        try:
            with self._lock:
                self._stats["tools_called"] += 1
            
            result = tool.handler(**arguments)
            
            content = []
            if isinstance(result, dict):
                if "content" in result:
                    content = result["content"]
                elif "text" in result:
                    content = [{"type": "text", "text": result["text"]}]
                else:
                    content = [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]
            elif isinstance(result, str):
                content = [{"type": "text", "text": result}]
            else:
                content = [{"type": "text", "text": str(result)}]
            
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"content": content, "isError": False}
            }
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            logger.error(f"[MCP Server] Tool '{tool_name}' error: {e}")
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": str(e)}
            }

    def handle_resources_list(self, request_id: Any) -> Dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"resources": self.list_resources()}
        }

    def handle_resources_read(self, request_id: Any, params: Dict) -> Dict:
        uri = params.get("uri", "")
        
        # Find matching resource template
        resource = None
        for template, res in self._resources.items():
            if self._match_uri_template(template, uri):
                resource = res
                break
        
        if not resource:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Resource '{uri}' not found"}
            }
        
        try:
            with self._lock:
                self._stats["resources_read"] += 1
            
            if resource.handler:
                content = resource.handler(uri)
            else:
                content = f"Resource: {uri}"
            
            contents = [{"uri": uri, "mimeType": resource.mime_type, "text": str(content)}]
            
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"contents": contents}
            }
        except Exception as e:
            with self._lock:
                self._stats["errors"] += 1
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": str(e)}
            }

    def handle_prompts_list(self, request_id: Any) -> Dict:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"prompts": self.list_prompts()}
        }

    def handle_prompts_get(self, request_id: Any, params: Dict) -> Dict:
        name = params.get("name", "")
        arguments = params.get("arguments", {})
        
        result = self.get_prompt(name, arguments)
        
        if "error" in result:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": result["error"]}
            }
        
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result
        }

    def _match_uri_template(self, template: str, uri: str) -> bool:
        """Match URI against template (supports {param} wildcards)."""
        import re
        pattern = re.escape(template).replace(r"\{[^}]+\}", "([^/]+)")
        return bool(re.match(f"^{pattern}$", uri))

    def dispatch(self, request: Dict) -> Dict:
        """Dispatch JSON-RPC request to appropriate handler."""
        method = request.get("method", "")
        request_id = request.get("id")
        params = request.get("params", {})
        
        # Update client activity
        client_id = params.get("_client_id")
        if client_id:
            self.update_client_activity(client_id)
        
        handlers = {
            "initialize": lambda: self.handle_initialize(request_id, params),
            "tools/list": lambda: self.handle_tools_list(request_id),
            "tools/call": lambda: self.handle_tools_call(request_id, params),
            "resources/list": lambda: self.handle_resources_list(request_id),
            "resources/read": lambda: self.handle_resources_read(request_id, params),
            "prompts/list": lambda: self.handle_prompts_list(request_id),
            "prompts/get": lambda: self.handle_prompts_get(request_id, params),
            "ping": lambda: {"jsonrpc": "2.0", "id": request_id, "result": {}},
        }
        
        handler = handlers.get(method)
        if handler:
            return handler()
        
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Method '{method}' not found"}
        }

    # ─── HTTP Server ────────────────────────────────────────────

    def start_http(self, host: str = "0.0.0.0", port: int = None) -> bool:
        """Inicia servidor HTTP para MCP over HTTP."""
        if self._running:
            return False
        
        port = port or config.MCP_SERVER_PORT
        
        class MCPRequestHandler(BaseHTTPRequestHandler):
            server_ref = self
            
            def do_POST(self):
                if self.path not in ("/mcp", "/mcp/v1", "/mcp/v1/"):
                    self.send_response(404)
                    self.end_headers()
                    return
                
                content_length = int(self.headers.get('Content-Length', 0))
                body = self.rfile.read(content_length).decode('utf-8')
                
                try:
                    request = json.loads(body)
                    # Add client tracking
                    client_ip = self.client_address[0]
                    request["params"] = request.get("params", {})
                    request["params"]["_client_id"] = client_ip
                    
                    response = self.server_ref.dispatch(request)
                    
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps(response).encode('utf-8'))
                except Exception as e:
                    logger.error(f"[MCP HTTP] Error: {e}")
                    self.send_response(500)
                    self.end_headers()
            
            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok", "server": self.server_ref.name}).encode())
                elif self.path in ("/mcp", "/mcp/v1", "/mcp/v1/"):
                    # MCP discovery endpoint
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({
                        "protocol": "mcp",
                        "version": "2025-03-26",
                        "server": self.server_ref.name,
                        "capabilities": ["tools", "resources", "prompts"]
                    }).encode())
                else:
                    self.send_response(404)
                    self.end_headers()
            
            def log_message(self, format, *args):
                pass  # Suppress default logging
        
        try:
            self._http_server = HTTPServer((host, port), MCPRequestHandler)
            self._running = True
            
            def serve():
                logger.info(f"[MCP Server] HTTP server started on {host}:{port}")
                self._http_server.serve_forever()
            
            self._server_thread = threading.Thread(target=serve, daemon=True)
            self._server_thread.start()
            
            return True
        except Exception as e:
            logger.error(f"[MCP Server] Failed to start HTTP: {e}")
            return False

    def stop_http(self):
        """Para o servidor HTTP."""
        if self._http_server:
            self._http_server.shutdown()
            self._http_server = None
            self._running = False

    # ─── Stdio Transport (for subprocess) ──────────────────────

    def run_stdio(self):
        """Run MCP server over stdin/stdout (for subprocess clients)."""
        logger.info("[MCP Server] Starting stdio transport")
        
        import sys
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                
                line = line.strip()
                if not line:
                    continue
                
                request = json.loads(line)
                response = self.dispatch(request)
                
                print(json.dumps(response, ensure_ascii=False), flush=True)
                
            except json.JSONDecodeError:
                continue
            except EOFError:
                break
            except Exception as e:
                logger.error(f"[MCP Stdio] Error: {e}")
                error_response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32603, "message": str(e)}
                }
                print(json.dumps(error_response), flush=True)

    # ─── Built-in Mythos AI Tools ──────────────────────────────

    def _register_builtin_tools(self):
        """Registra ferramentas nativas do Mythos AI."""
        
        # File operations
        self.register_tool(
            name="read_file",
            description="Lê o conteúdo de um arquivo",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Caminho do arquivo"},
                },
                "required": ["path"]
            },
            handler=self._builtin_read_file,
            category="file"
        )
        
        self.register_tool(
            name="write_file",
            description="Escreve conteúdo em um arquivo",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Caminho do arquivo"},
                    "content": {"type": "string", "description": "Conteúdo a escrever"},
                },
                "required": ["path", "content"]
            },
            handler=self._builtin_write_file,
            category="file"
        )
        
        self.register_tool(
            name="list_files",
            description="Lista arquivos em um diretório",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Caminho do diretório"},
                    "pattern": {"type": "string", "description": "Padrão glob opcional"},
                },
                "required": ["path"]
            },
            handler=self._builtin_list_files,
            category="file"
        )
        
        # Code execution
        self.register_tool(
            name="execute_python",
            description="Executa código Python e retorna resultado",
            input_schema={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Código Python para executar"},
                    "timeout": {"type": "integer", "description": "Timeout em segundos", "default": 30},
                },
                "required": ["code"]
            },
            handler=self._builtin_execute_python,
            category="code"
        )
        
        # Web search
        self.register_tool(
            name="web_search",
            description="Busca na web usando DuckDuckGo",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Termo de busca"},
                    "max_results": {"type": "integer", "default": 8},
                },
                "required": ["query"]
            },
            handler=self._builtin_web_search,
            category="web"
        )
        
        # GitHub operations
        self.register_tool(
            name="github_search",
            description="Busca repositórios no GitHub",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Query de busca"},
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["query"]
            },
            handler=self._builtin_github_search,
            category="github"
        )
        
        # Agent delegation
        self.register_tool(
            name="delegate_to_agent",
            description="Delegar tarefa para um agente especializado",
            input_schema={
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "enum": ["Codificador", "Criador", "Clonador", "Aprendiz", "WebScraper", "Planejador", "Analisador"]},
                    "task": {"type": "string", "description": "Descrição da tarefa"},
                    "context": {"type": "string", "description": "Contexto adicional"},
                },
                "required": ["agent", "task"]
            },
            handler=self._builtin_delegate_agent,
            category="agent"
        )
        
        # Register built-in resources
        self.register_resource(
            uri_template="file://{path}",
            name="File Resource",
            description="Acesso a arquivos do workspace",
            mime_type="text/plain",
            handler=self._resource_file_handler
        )
        
        self.register_resource(
            uri_template="workspace://{path}",
            name="Workspace Resource",
            description="Acesso a arquivos do workspace do Mythos AI",
            mime_type="text/plain",
            handler=self._resource_workspace_handler
        )
        
        # Register built-in prompts
        self.register_prompt(
            name="code_review",
            description="Template para revisão de código",
            arguments=[
                {"name": "code", "description": "Código para revisar", "required": True},
                {"name": "language", "description": "Linguagem de programação", "required": False},
            ],
            handler=lambda args: f"Revise este código {args.get('language', '')}:\n```\n{args.get('code', '')}\n```\n\nFoque em: bugs, performance, legibilidade, segurança."
        )
        
        self.register_prompt(
            name="explain_concept",
            description="Template para explicar conceitos técnicos",
            arguments=[
                {"name": "concept", "description": "Conceito a explicar", "required": True},
                {"name": "audience", "description": "Público-alvo (beginner/intermediate/expert)", "required": False},
            ],
            handler=lambda args: f"Explique o conceito '{args.get('concept', '')}' para um público {args.get('audience', 'intermediate')}. Use exemplos práticos e analogias."
        )

    # ─── Built-in Tool Handlers ────────────────────────────────

    def _builtin_read_file(self, path: str) -> Dict:
        try:
            # Security: restrict to workspace
            full_path = os.path.join(config.WORKSPACE_DIR, path)
            if not full_path.startswith(config.BASE_DIR):
                return {"error": "Acesso negado: fora do workspace"}
            
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return {"content": [{"type": "text", "text": content}]}
        except Exception as e:
            return {"error": str(e)}

    def _builtin_write_file(self, path: str, content: str) -> Dict:
        try:
            full_path = os.path.join(config.WORKSPACE_DIR, path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(content)
            return {"content": [{"type": "text", "text": f"Arquivo salvo: {path}"}]}
        except Exception as e:
            return {"error": str(e)}

    def _builtin_list_files(self, path: str, pattern: str = None) -> Dict:
        try:
            full_path = os.path.join(config.WORKSPACE_DIR, path)
            if not full_path.startswith(config.BASE_DIR):
                return {"error": "Acesso negado"}
            
            import glob
            search_pattern = os.path.join(full_path, pattern or "**")
            files = glob.glob(search_pattern, recursive=True)
            
            rel_files = [os.path.relpath(f, config.WORKSPACE_DIR) for f in files]
            return {"content": [{"type": "text", "text": "\n".join(rel_files)}]}
        except Exception as e:
            return {"error": str(e)}

    def _builtin_execute_python(self, code: str, timeout: int = 30) -> Dict:
        try:
            import subprocess
            result = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=config.WORKSPACE_DIR,
            )
            output = result.stdout
            if result.stderr:
                output += f"\nSTDERR:\n{result.stderr}"
            return {"content": [{"type": "text", "text": output or "(sem saída)"}]}
        except subprocess.TimeoutExpired:
            return {"error": f"Timeout após {timeout}s"}
        except Exception as e:
            return {"error": str(e)}

    def _builtin_web_search(self, query: str, max_results: int = 8) -> Dict:
        try:
            from agents.web_scraper import WebScraperAgent
            scraper = WebScraperAgent()
            result = scraper.execute_task({
                "type": "web_search",
                "description": query,
                "params": {"query": query, "max_results": max_results}
            })
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
        except Exception as e:
            return {"error": str(e)}

    def _builtin_github_search(self, query: str, limit: int = 10) -> Dict:
        try:
            import requests
            url = "https://api.github.com/search/repositories"
            params = {"q": query, "per_page": limit, "sort": "stars"}
            resp = requests.get(url, params=params, timeout=10)
            data = resp.json()
            
            items = []
            for repo in data.get("items", [])[:limit]:
                items.append({
                    "name": repo["full_name"],
                    "description": repo["description"],
                    "stars": repo["stargazers_count"],
                    "url": repo["html_url"],
                    "language": repo["language"],
                })
            return {"content": [{"type": "text", "text": json.dumps(items, ensure_ascii=False)}]}
        except Exception as e:
            return {"error": str(e)}

    def _builtin_delegate_agent(self, agent: str, task: str, context: str = "") -> Dict:
        try:
            from agents.orchestrator import orchestrator
            result = orchestrator.delegate_task(agent, {
                "type": "general",
                "description": task,
                "params": {"context": context}
            })
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
        except Exception as e:
            return {"error": str(e)}

    # ─── Resource Handlers ────────────────────────────────────

    def _resource_file_handler(self, uri: str) -> str:
        path = uri.replace("file://", "")
        try:
            full_path = os.path.join(config.BASE_DIR, path)
            with open(full_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error reading {uri}: {e}"

    def _resource_workspace_handler(self, uri: str) -> str:
        path = uri.replace("workspace://", "")
        try:
            full_path = os.path.join(config.WORKSPACE_DIR, path)
            with open(full_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error reading {uri}: {e}"

    # ─── Stats ────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                **self._stats,
                "tools_registered": len(self._tools),
                "resources_registered": len(self._resources),
                "prompts_registered": len(self._prompts),
                "clients_connected": len(self._clients),
                "running": self._running,
            }


# ─── Singleton ────────────────────────────────────────────────

mcp_server = MCPServer()