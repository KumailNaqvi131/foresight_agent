"""Single-process agent: wires config, hardware, model manager, knowledge base, MCP and
the orchestrator together (section 7, monolithic architecture)."""
from __future__ import annotations

import logging
from pathlib import Path

from .config import Config, load_config
from .hardware import ResourceMonitor, detect_hardware
from .knowledge import KnowledgeBase
from .manager import ModelManager
from .mcp import MCPManager, ToolContext, register_builtin_servers
from .metrics import Metrics
from .orchestrator.core import Orchestrator, ResearchState

log = logging.getLogger(__name__)


class ResearchAgent:
    def __init__(self, cfg: Config | None = None, force_backend: str | None = None,
                 monitor: bool = True):
        self.cfg = cfg or load_config()
        self.metrics = Metrics()
        self.hw = detect_hardware(str(self.cfg.base_dir))
        self.monitor = ResourceMonitor(track_gpu=bool(self.hw.gpus))
        if monitor:
            self.monitor.start()
        self.manager = ModelManager(self.cfg, self.metrics, self.hw, force_backend)
        self.kb = KnowledgeBase(self.manager)
        self.mcp = MCPManager(self.metrics)
        self.tool_ctx = ToolContext(self.manager, self.kb,
                                    [self.cfg.base_dir, self.cfg.data_dir],
                                    self.cfg.raw.get("tools", {}))
        register_builtin_servers(self.mcp, self.tool_ctx)
        self._attach_external_servers()
        self.orchestrator = Orchestrator(self)

    def _attach_external_servers(self):
        for name, spec in self.cfg.raw.get("mcp_servers", {}).items():
            try:
                from .mcp.bridge import ExternalMCPServer
                ext = ExternalMCPServer(name, spec["command"], spec.get("args", []), spec.get("env"))
                ext.register_into(self.mcp)
                log.info("attached external MCP server '%s'", name)
            except Exception as e:  # noqa: BLE001
                log.warning("could not attach MCP server '%s': %s", name, e)

    def research(self, question: str, attachments: list[str | Path] | None = None,
                 use_planner_model: bool = True, report_name: str | None = None) -> ResearchState:
        return self.orchestrator.run(question, [str(a) for a in attachments or []],
                                     use_planner_model, report_name)

    def close(self):
        self.manager.shutdown()
        self.mcp.close()
        self.monitor.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
