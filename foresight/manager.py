"""Model Manager (sections 14, 15, 17): models as dynamically managed resources.

    model = manager.acquire("researcher")
    result = model.chat(messages)
    manager.release("researcher")

acquire(): already loaded? -> use it. Otherwise check memory, evict unpinned models
until the new one fits (or fail: feasibility before performance), pick context size +
GPU offload, load, and record timings.

Eviction policies:
  lru    keep released models; under pressure evict the least recently used one.
  eager  unload a model as soon as it is released (lowest memory, most reloads).
  plan   plan-aware (Foresight). The orchestrator passes the sequence of models the
         research plan will need (set_future). Under pressure the manager evicts the model
         whose next use is furthest in the future (Belady's MIN), and when it switches to
         a new model it drops resident models the plan will not use again. If the run
         leaves the predicted plan, it falls back to LRU.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil

from .config import Config, ModelSpec
from .hardware import GB, HardwareInfo, detect_hardware, query_gpus
from .metrics import Metrics
from .runtime import BACKENDS, BackendUnavailable, GenResult, LoadedModel
from .scheduler import Decision, Placement, Scheduler

log = logging.getLogger(__name__)


@dataclass
class Slot:
    model: LoadedModel
    placement: Placement
    simulated: bool
    pins: int = 0
    last_used: float = field(default_factory=time.time)
    measured_rss_gb: float | None = None


class ManagedModel:
    """Thin proxy that times every call and serves repeated prompts from the result cache."""

    def __init__(self, manager: "ModelManager", model: LoadedModel):
        self._m = manager
        self._model = model

    def __getattr__(self, item):
        return getattr(self._model, item)

    def chat(self, messages, **kw) -> GenResult:
        cache_key = None
        if self._m.result_cache_enabled:
            blob = json.dumps([self._model.name, self._model.backend, messages,
                               {k: v for k, v in kw.items() if k != "images"},
                               kw.get("images")], sort_keys=True, default=str)
            cache_key = hashlib.sha256(blob.encode()).hexdigest()
            hit = self._m.cache_get(cache_key)
            if hit is not None:
                self._m.metrics.record("cache_hit", model=self._model.name, task=kw.get("task"))
                return GenResult(**hit)
        with self._m.metrics.timer("generate", model=self._model.name,
                                   task=kw.get("task"), backend=self._model.backend) as info:
            res = self._model.chat(messages, **kw)
            info.update(prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens)
        if cache_key:
            self._m.cache_put(cache_key, res.__dict__)
        return res

    def embed(self, texts):
        with self._m.metrics.timer("embed", model=self._model.name, n=len(texts)):
            return self._model.embed(texts)

    def embed_images(self, paths):
        with self._m.metrics.timer("embed_images", model=self._model.name, n=len(paths)):
            return self._model.embed_images(paths)


class ModelManager:
    def __init__(self, cfg: Config, metrics: Metrics | None = None,
                 hw: HardwareInfo | None = None, force_backend: str | None = None):
        self.cfg = cfg
        self.metrics = metrics or Metrics()
        self.hw = hw or detect_hardware(str(cfg.base_dir))
        self.specs = cfg.model_specs()
        self.scheduler = Scheduler(cfg, self.hw, self.specs)
        self.force_backend = force_backend
        self.max_resident = int(cfg.system.get("max_resident_models", 1))
        self.policy = cfg.system.get("eviction_policy", "lru")  # "lru" | "eager" | "plan"
        if self.policy not in ("lru", "eager", "plan"):
            raise ValueError(f"unknown eviction_policy '{self.policy}' (use lru, eager or plan)")
        self._future: list[str] | None = None  # predicted model sequence (plan policy)
        self.peak_resident_gb = 0.0  # highest estimated RAM+VRAM of co-resident models
        self.fallback = bool(cfg.system.get("fallback_to_stub", True))
        self.result_cache_enabled = bool(cfg.system.get("result_cache", True))
        self.loaded: "OrderedDict[str, Slot]" = OrderedDict()  # LRU order: first = oldest
        self._backends: dict = {}
        self._lock = threading.RLock()
        self._last_active: str | None = None
        self.fallbacks: dict[str, str] = {}
        self._cache_dir = cfg.data_dir / "result_cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    # --- backends --------------------------------------------------------------
    def backend(self, name: str):
        if name not in self._backends:
            if name not in BACKENDS:
                raise ValueError(f"unknown backend '{name}'")
            self._backends[name] = BACKENDS[name](self.cfg.runtime(name), self.cfg.models_dir,
                                                  self.cfg.data_dir / "logs")
        return self._backends[name]

    def backend_for(self, spec: ModelSpec) -> str:
        """The backend a spec will actually use (after forcing / fallback)."""
        if self.force_backend:
            return self.force_backend
        try:
            self.backend(spec.backend).check(spec)
            return spec.backend
        except BackendUnavailable as e:
            if not self.fallback:
                raise
            if spec.name not in self.fallbacks:
                log.warning("model '%s': %s -> using stub backend", spec.name, e)
            self.fallbacks[spec.name] = str(e)
            return "stub"

    # --- accounting ------------------------------------------------------------
    def resident_ram_gb(self) -> float:
        return sum(s.placement.ram_gb for s in self.loaded.values())

    def simulated_ram_gb(self) -> float:
        return sum(s.placement.ram_gb for s in self.loaded.values() if s.simulated)

    def resident_vram_gb(self) -> float:
        return sum(s.placement.vram_gb for s in self.loaded.values())

    def free_ram_gb(self) -> float:
        return self.scheduler.free_budget_gb(self.resident_ram_gb(), self.simulated_ram_gb())

    def free_vram_gb(self) -> float:
        if not self.scheduler.use_gpu:
            return 0.0
        live = query_gpus()
        live_free = sum(g.vram_free_gb for g in live) if live else self.hw.vram_free_gb
        # Simulated models don't touch the real GPU; subtract them explicitly.
        sim = sum(s.placement.vram_gb for s in self.loaded.values() if s.simulated)
        return max(0.0, live_free - sim)

    def status(self) -> dict:
        return {
            "budget_gb": round(self.scheduler.total_budget_gb(), 2),
            "free_gb": round(self.free_ram_gb(), 2),
            "max_resident": self.max_resident,
            "loaded": [{"model": n, "backend": s.model.backend, "ctx": s.placement.ctx,
                        "gpu_layers": s.placement.gpu_layers, "est_ram_gb": s.placement.ram_gb,
                        "est_vram_gb": s.placement.vram_gb, "pins": s.pins,
                        "measured_rss_gb": s.measured_rss_gb}
                       for n, s in self.loaded.items()],
        }

    # --- eviction ----------------------------------------------------------------
    def _evictable(self) -> list[str]:
        return [n for n, s in self.loaded.items() if s.pins == 0]

    # --- plan-aware scheduling -----------------------------------------------------
    def set_future(self, models: list[str]):
        """Tell the manager which models the plan will use, in order (plan policy)."""
        with self._lock:
            seq: list[str] = []
            for m in models:
                if m in self.specs and (not seq or seq[-1] != m):
                    seq.append(m)
            self._future = seq
            self.metrics.record("plan_models", sequence=list(seq))
            if self.policy == "plan":
                self._drop_not_needed(keep=None)

    def clear_future(self):
        with self._lock:
            self._future = None

    def next_use(self, name: str) -> float:
        """Distance (in model switches) to the next predicted use; inf if never/unknown."""
        if self._future and name in self._future:
            return float(self._future.index(name))
        return float("inf")

    def _advance_future(self, name: str) -> bool:
        """Consume the prediction for this acquire. True if it was on the predicted path."""
        if self._future is None or name not in self._future:
            return False
        del self._future[:self._future.index(name) + 1]
        return True

    def _drop_not_needed(self, keep: str | None):
        for n in self._evictable():
            if n != keep and n not in self._future:
                self.evict(n, reason="not_needed")

    def _choose_victim(self, victims: list[str]) -> str:
        if self.policy == "plan" and self._future is not None:
            # Belady: furthest next use first; ties (e.g. never used again) -> least recent.
            order = {n: i for i, n in enumerate(self.loaded)}
            return max(victims, key=lambda n: (self.next_use(n), -order[n]))
        return victims[0]  # LRU: the OrderedDict keeps the least recently used first

    def evict(self, name: str, reason: str = "pressure"):
        with self._lock:
            slot = self.loaded.pop(name, None)
            if slot is None:
                return
            t = time.perf_counter()
            slot.model.close()
            self.metrics.record("model_evict", model=name, reason=reason,
                                freed_gb=slot.placement.ram_gb,
                                seconds=round(time.perf_counter() - t, 4))
            log.info("evicted %s (%s)", name, reason)

    def _make_room(self, spec: ModelSpec, needed_tokens: int) -> Placement:
        while True:
            free = self.free_ram_gb()
            vram = self.free_vram_gb()
            p = self.scheduler.choose_context(spec, needed_tokens, free, vram)
            if p is not None and len(self.loaded) < self.max_resident:
                return p
            victims = self._evictable()
            if not victims:
                if p is None:
                    raise MemoryError(
                        f"cannot load '{spec.name}': needs ~{spec.footprint_gb(min(self.scheduler.ctx_sizes)):.2f} GB, "
                        f"{free:.2f} GB free and no unpinned model left to evict")
                raise MemoryError(f"cannot load '{spec.name}': max_resident_models="
                                  f"{self.max_resident} reached and all are in use")
            reason = "memory" if p is None else ("plan" if self.policy == "plan" else "lru")
            self.evict(self._choose_victim(victims), reason=reason)

    # --- acquire / release ---------------------------------------------------------
    def acquire(self, name: str, needed_tokens: int = 2048) -> ManagedModel:
        with self._lock:
            if name not in self.specs:
                raise KeyError(f"unknown model '{name}' (have: {', '.join(self.specs)})")
            switched = self._last_active != name
            if self._last_active and switched:
                self.metrics.record("model_switch", src=self._last_active, dst=name)
            self._last_active = name
            # Repeated calls to the same model (e.g. one embed per claim) are one plan step.
            if switched and self._advance_future(name) and self.policy == "plan":
                self._drop_not_needed(keep=name)

            slot = self.loaded.get(name)
            if slot is None:
                spec = self.specs[name]
                backend_name = self.backend_for(spec)
                placement = self._make_room(spec, needed_tokens)
                with self.metrics.timer("model_load", model=name, backend=backend_name,
                                        ctx=placement.ctx, gpu_layers=placement.gpu_layers,
                                        est_ram_gb=placement.ram_gb) as info:
                    model = self.backend(backend_name).load(spec, placement.ctx,
                                                            placement.gpu_layers)
                    rss = self._measure(model)
                    info["measured_rss_gb"] = rss
                self.scheduler.record_load(name, self.metrics.of("model_load")[-1]["seconds"])
                slot = Slot(model=model, placement=placement,
                            simulated=(backend_name == "stub"), measured_rss_gb=rss)
                self.loaded[name] = slot
                self.peak_resident_gb = max(self.peak_resident_gb,
                                            self.resident_ram_gb() + self.resident_vram_gb())
            self.loaded.move_to_end(name)
            slot.pins += 1
            slot.last_used = time.time()
            return ManagedModel(self, slot.model)

    def release(self, name: str):
        with self._lock:
            slot = self.loaded.get(name)
            if slot is None:
                return
            slot.pins = max(0, slot.pins - 1)
            slot.last_used = time.time()
            if slot.pins == 0 and self.policy == "eager":
                self.evict(name, reason="released")

    @contextmanager
    def use(self, name: str, needed_tokens: int = 2048):
        m = self.acquire(name, needed_tokens)
        try:
            yield m
        finally:
            self.release(name)

    def select(self, task: str, needed_tokens: int = 2048,
               allowed: list[str] | None = None) -> Decision:
        d = self.scheduler.select(task, set(self.loaded), needed_tokens,
                                  self.free_vram_gb() + self.resident_vram_gb(), allowed)
        self.metrics.record("schedule", task=task, chosen=d.model, score=d.score,
                            candidates=d.candidates)
        return d

    @contextmanager
    def for_task(self, task: str, needed_tokens: int = 2048, allowed: list[str] | None = None):
        """Pick the best feasible model for a task type and hold it for the block."""
        d = self.select(task, needed_tokens, allowed)
        with self.use(d.model, needed_tokens) as m:
            yield m

    def shutdown(self):
        for name in list(self.loaded):
            self.evict(name, reason="shutdown")

    # --- helpers -------------------------------------------------------------------
    @staticmethod
    def _measure(model: LoadedModel) -> float | None:
        pid = model.pid()
        if not pid:
            return None
        try:
            return round(psutil.Process(pid).memory_info().rss / GB, 3)
        except psutil.Error:
            return None

    def cache_get(self, key: str):
        p = self._cache_dir / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def cache_put(self, key: str, value: dict):
        (self._cache_dir / f"{key}.json").write_text(json.dumps(value))
