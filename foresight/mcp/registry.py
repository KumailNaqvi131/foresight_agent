"""Tool registry and MCP Manager (section 13).

Every capability is a tool with a JSON schema, grouped into servers (research,
filesystem, document, knowledge, vision, compute). In the single-process design the
built-in servers run in-process; the same registry can be exposed as a real MCP
server (`foresight mcp-serve`) and external MCP servers can be attached.
"""
from __future__ import annotations

import inspect
import json
import time
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    server: str
    description: str
    fn: Callable[..., Any]
    input_schema: dict

    def spec(self) -> dict:
        return {"name": self.name, "server": self.server, "description": self.description,
                "inputSchema": self.input_schema}


@dataclass
class ToolResult:
    ok: bool
    content: Any = None
    error: str | None = None

    def text(self, limit: int = 4000) -> str:
        if not self.ok:
            return f"ERROR: {self.error}"
        c = self.content if isinstance(self.content, str) else json.dumps(self.content, indent=1,
                                                                         default=str)
        return c if len(c) <= limit else c[:limit] + " …"


_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean",
               dict: "object", list: "array"}


def _json_type(ann) -> dict:
    origin = typing.get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        return _json_type(args[0]) if args else {}
    if origin in (list, tuple):
        args = typing.get_args(ann)
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    return {"type": _PY_TO_JSON.get(ann, "string")}


def schema_from_signature(fn: Callable) -> dict:
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        props[name] = _json_type(hints.get(name, str))
        if p.default is inspect.Parameter.empty:
            required.append(name)
        else:
            props[name]["default"] = p.default
    return {"type": "object", "properties": props, "required": required}


class MCPManager:
    def __init__(self, metrics=None):
        self.tools: dict[str, Tool] = {}
        self.metrics = metrics
        self.external: list = []

    def tool(self, server: str, name: str | None = None):
        """Decorator registering a function as a tool on a server."""
        def deco(fn):
            tname = name or fn.__name__
            self.tools[tname] = Tool(tname, server, inspect.getdoc(fn) or "", fn,
                                     schema_from_signature(fn))
            return fn
        return deco

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def servers(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for t in self.tools.values():
            out.setdefault(t.server, []).append(t.name)
        return out

    def list_tools(self, servers: list[str] | None = None) -> list[dict]:
        return [t.spec() for t in self.tools.values() if not servers or t.server in servers]

    def call(self, name: str, args: dict | None = None) -> ToolResult:
        args = args or {}
        tool = self.tools.get(name)
        start = time.perf_counter()
        if tool is None:
            res = ToolResult(False, error=f"unknown tool '{name}'")
        else:
            try:
                allowed = set(tool.input_schema["properties"])
                res = ToolResult(True, tool.fn(**{k: v for k, v in args.items() if k in allowed}))
            except Exception as e:  # noqa: BLE001 - tool errors are returned, not raised
                res = ToolResult(False, error=f"{type(e).__name__}: {e}")
        if self.metrics:
            self.metrics.record("tool_call", tool=name, ok=res.ok,
                                server=tool.server if tool else None,
                                seconds=round(time.perf_counter() - start, 4),
                                error=res.error)
        return res

    def close(self):
        for ext in self.external:
            ext.close()
