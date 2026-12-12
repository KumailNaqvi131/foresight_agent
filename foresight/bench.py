"""Benchmarks for objective 6 (runtime comparison) and 7 (experimental evaluation)."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .config import load_config
from .manager import ModelManager
from .metrics import Metrics

PROMPT = [{"role": "user", "content": "Explain in three sentences why quantization reduces the "
                                      "memory needed to run a language model."}]


def bench_models(cfg, models: list[str] | None = None, backend: str | None = None,
                 repeats: int = 3, max_tokens: int = 128) -> list[dict]:
    """Per model: cold load time, generation latency, tokens/s, measured RSS, unload time."""
    rows = []
    metrics = Metrics()
    mgr = ModelManager(cfg, metrics, force_backend=backend)
    mgr.result_cache_enabled = False
    for name in models or list(mgr.specs):
        spec = mgr.specs[name]
        row = {"model": name, "backend": backend or mgr.backend_for(spec)}
        try:
            t = time.perf_counter()
            m = mgr.acquire(name)
            row["load_s"] = round(time.perf_counter() - t, 3)
            row["ctx"], row["gpu_layers"] = m.ctx, m.gpu_layers
            row["measured_rss_gb"] = mgr.loaded[name].measured_rss_gb
            row["est_ram_gb"] = mgr.loaded[name].placement.ram_gb
            lat, tps = [], []
            for _ in range(repeats):
                if spec.embedding or spec.role == "vision_encoder":
                    t = time.perf_counter()
                    if spec.role == "vision_encoder":
                        row["note"] = "encoder: timed text embedding"
                    m.embed(["memory-aware scheduling of local models"] * 16)
                    lat.append(time.perf_counter() - t)
                else:
                    t = time.perf_counter()
                    r = m.chat(PROMPT, max_tokens=max_tokens, temperature=0.0, task="synthesize")
                    dt = time.perf_counter() - t
                    lat.append(dt)
                    if r.completion_tokens:
                        tps.append(r.completion_tokens / dt)
            row["latency_s_mean"] = round(statistics.mean(lat), 3)
            row["tokens_per_s"] = round(statistics.mean(tps), 2) if tps else None
            mgr.release(name)
            t = time.perf_counter()
            mgr.evict(name, reason="bench")
            row["unload_s"] = round(time.perf_counter() - t, 3)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            mgr.shutdown()
        rows.append(row)
    mgr.shutdown()
    return rows


def bench_switching(cfg, sequence: list[str], backend: str | None = None,
                    max_resident: int | None = None, policy: str | None = None) -> dict:
    """Run an acquire/release sequence and report load/evict counts and total switch overhead."""
    over = {"system": {}}
    if max_resident is not None:
        over["system"]["max_resident_models"] = max_resident
    if policy:
        over["system"]["eviction_policy"] = policy
    cfg2 = _with(cfg or load_config(), over)
    metrics = Metrics()
    mgr = ModelManager(cfg2, metrics, force_backend=backend)
    t = time.perf_counter()
    if mgr.policy == "plan":
        mgr.set_future(sequence)  # the whole sequence is known in advance
    for name in sequence:
        with mgr.use(name):
            pass
    total = time.perf_counter() - t
    mgr.shutdown()
    s = metrics.summary()
    return {"sequence": sequence, "max_resident": mgr.max_resident, "policy": mgr.policy,
            "loads": s["model_loads"], "evictions": s["model_evictions"],
            "load_s": s["total_load_s"], "total_s": round(total, 3)}


def _with(cfg, over):
    from .config import Config, _deep_merge
    return Config(_deep_merge(cfg.raw, over), cfg.base_dir)


def save(results, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    return path


def table(rows: list[dict]) -> str:
    if not rows:
        return "(no results)"
    cols = list(dict.fromkeys(k for r in rows for k in r))
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    out = [line, "-" * len(line)]
    out += ["  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join(out)
