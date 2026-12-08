"""Experimental measurement (objective 7): load times, latency, tokens/s, switches, tools."""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path


class Metrics:
    def __init__(self):
        self.events: list[dict] = []
        self._lock = threading.Lock()
        self.t0 = time.time()

    def record(self, kind: str, **data):
        with self._lock:
            self.events.append({"kind": kind, "t": round(time.time() - self.t0, 4), **data})

    @contextmanager
    def timer(self, kind: str, **data):
        start = time.perf_counter()
        info: dict = {}
        try:
            yield info
        finally:
            self.record(kind, seconds=round(time.perf_counter() - start, 4), **data, **info)

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["kind"] == kind]

    def summary(self) -> dict:
        loads = self.of("model_load")
        gens = self.of("generate")
        per_model: dict[str, dict] = defaultdict(lambda: {"loads": 0, "load_s": 0.0, "calls": 0,
                                                         "gen_s": 0.0, "tokens": 0})
        for e in loads:
            m = per_model[e["model"]]
            m["loads"] += 1
            m["load_s"] += e["seconds"]
        for e in gens:
            m = per_model[e["model"]]
            m["calls"] += 1
            m["gen_s"] += e["seconds"]
            m["tokens"] += e.get("completion_tokens", 0)
        for m in per_model.values():
            m["tokens_per_s"] = round(m["tokens"] / m["gen_s"], 2) if m["gen_s"] > 0 else None
            m["load_s"] = round(m["load_s"], 3)
            m["gen_s"] = round(m["gen_s"], 3)
        tools = self.of("tool_call")
        return {
            "wall_time_s": round(time.time() - self.t0, 3),
            "model_loads": len(loads),
            "model_evictions": sum(1 for e in self.of("model_evict")
                                   if e.get("reason") not in ("shutdown", "bench")),
            "model_switches": len(self.of("model_switch")),
            "total_load_s": round(sum(e["seconds"] for e in loads), 3),
            "total_generate_s": round(sum(e["seconds"] for e in gens), 3),
            "tool_calls": len(tools),
            "tool_errors": sum(1 for e in tools if not e.get("ok", True)),
            "tools_used": sorted({e["tool"] for e in tools}),
            "per_model": dict(per_model),
        }

    def save(self, path: Path):
        path.write_text(json.dumps({"summary": self.summary(), "events": self.events}, indent=2))
