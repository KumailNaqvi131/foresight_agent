"""Bridges between the in-process tool registry and the real Model Context Protocol.

* `serve()` exposes every built-in tool as an MCP server over stdio, so other MCP
  clients (Claude Desktop, IDEs, other agents) can use them.
* `ExternalMCPServer` connects to an external MCP server (stdio) and registers its
  tools in the registry, so models can call them exactly like built-in tools.

Works with the `mcp` Python SDK 1.x (FastMCP) and 2.x (MCPServer).
"""
from __future__ import annotations

import asyncio
import threading

from .registry import MCPManager, Tool


def _server_class():
    try:
        from mcp.server.mcpserver import MCPServer  # SDK 2.x
        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # SDK 1.x
        return FastMCP


def build_server(registry: MCPManager, name: str = "foresight"):
    server = _server_class()(name)
    for tool in registry.tools.values():
        server.add_tool(tool.fn, name=tool.name,
                        description=f"[{tool.server}] {tool.description}")
    return server


def serve(registry: MCPManager, transport: str = "stdio"):
    build_server(registry).run(transport)


class ExternalMCPServer:
    """A stdio MCP server running as a child process, driven from a private event loop."""

    def __init__(self, name: str, command: str, args: list[str] | None = None,
                 env: dict | None = None, timeout_s: float = 60):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self.name = name
        self.timeout_s = timeout_s
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True,
                                        name=f"mcp-{name}")
        self._thread.start()
        self._ready = threading.Event()
        self._closing: asyncio.Event | None = None
        self._session = None
        self._error: BaseException | None = None
        params = StdioServerParameters(command=command, args=args or [], env=env)

        async def runner():
            self._closing = asyncio.Event()
            try:
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        self._session = session
                        self._ready.set()
                        await self._closing.wait()
            except BaseException as e:  # noqa: BLE001
                self._error = e
                self._ready.set()

        self._task = asyncio.run_coroutine_threadsafe(runner(), self._loop)
        if not self._ready.wait(timeout_s) or self._error:
            raise RuntimeError(f"MCP server '{name}' failed to start: {self._error}")

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout_s)

    def list_tools(self) -> list:
        return self._run(self._session.list_tools()).tools

    def call(self, tool: str, arguments: dict):
        res = self._run(self._session.call_tool(tool, arguments))
        texts = [getattr(c, "text", str(c)) for c in getattr(res, "content", [])]
        if getattr(res, "isError", False) or getattr(res, "is_error", False):
            raise RuntimeError("\n".join(texts))
        structured = getattr(res, "structuredContent", None) or getattr(res, "structured_content", None)
        return structured if structured is not None else "\n".join(texts)

    def register_into(self, registry: MCPManager, prefix: bool = True):
        for t in self.list_tools():
            tname = f"{self.name}.{t.name}" if prefix else t.name
            schema = getattr(t, "inputSchema", None) or getattr(t, "input_schema", None) or \
                {"type": "object", "properties": {}}
            schema.setdefault("properties", {})

            def fn(_t=t.name, **kwargs):
                return self.call(_t, kwargs)
            registry.register(Tool(tname, self.name, t.description or "", fn, schema))
        registry.external.append(self)

    def close(self):
        if self._closing is not None:
            self._loop.call_soon_threadsafe(self._closing.set)
            try:
                self._task.result(5)
            except Exception:  # noqa: BLE001
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
