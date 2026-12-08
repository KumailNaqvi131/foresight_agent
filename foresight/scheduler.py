"""Memory-aware scheduling (sections 16 and 18).

    score = suitability - w_mem * memory_gb - w_load * load_cost_s - w_lat * latency_cost
    subject to: model memory + runtime memory + OS reserve < available memory

Feasibility is checked first: a model that cannot fit even after evicting every
other model is never chosen.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Config, ModelSpec
from .hardware import HardwareInfo, available_ram_gb

DISK_GBPS = 1.5  # prior for load time before we have measurements


@dataclass
class Placement:
    """How a model should be loaded: context size, GPU layers and the RAM it will cost."""
    ctx: int
    gpu_layers: int
    ram_gb: float
    vram_gb: float


@dataclass
class Decision:
    model: str
    task: str
    score: float
    placement: Placement
    loaded: bool
    candidates: list[dict]


class Scheduler:
    def __init__(self, cfg: Config, hw: HardwareInfo, specs: dict[str, ModelSpec]):
        self.cfg = cfg
        self.hw = hw
        self.specs = specs
        sc = cfg.scheduler
        self.ctx_sizes = sorted(sc.get("context_sizes", [2048, 4096]))
        self.w_mem, self.w_load, self.w_lat = sc["w_memory"], sc["w_load"], sc["w_latency"]
        self.reserve = float(cfg.system.get("reserve_gb", 1.5))
        self.use_gpu = bool(cfg.system.get("use_gpu", True)) and bool(hw.gpus)
        self.load_history: dict[str, list[float]] = {}

    # --- memory budget -----------------------------------------------------
    def total_budget_gb(self) -> float:
        """Memory available to models when nothing is loaded."""
        fixed = float(self.cfg.system.get("memory_budget_gb", 0) or 0)
        if fixed > 0:
            return max(0.0, fixed - self.reserve)
        return max(0.0, self.hw.ram_available_gb - self.reserve)

    def free_budget_gb(self, resident_ram_gb: float, simulated_ram_gb: float = 0.0) -> float:
        """Memory left for a new model given what is currently resident.

        With a fixed budget we subtract our own accounting. Otherwise we read the live
        system value, which already reflects real runtime processes; only *simulated*
        (stub) models have to be subtracted explicitly.
        """
        fixed = float(self.cfg.system.get("memory_budget_gb", 0) or 0)
        if fixed > 0:
            return self.total_budget_gb() - resident_ram_gb
        return available_ram_gb() - self.reserve - simulated_ram_gb

    # --- placement ---------------------------------------------------------
    def gpu_fraction(self, spec: ModelSpec, ctx: int, vram_free_gb: float) -> float:
        if not self.use_gpu or spec.backend not in ("llamacpp", "hf_clip", "stub"):
            return 0.0
        need = spec.footprint_gb(ctx)
        usable = max(0.0, vram_free_gb - 0.5)
        return max(0.0, min(1.0, usable / need)) if need > 0 else 0.0

    def placement(self, spec: ModelSpec, ctx: int, vram_free_gb: float) -> Placement:
        frac = self.gpu_fraction(spec, ctx, vram_free_gb)
        layers = int(spec.n_layers * frac) if frac < 1 else 999
        foot = spec.footprint_gb(ctx)
        # Offloaded layers live in VRAM; keep ~15% of weights in RAM for buffers/mmap.
        ram = foot * (1 - frac) + spec.size_gb * 0.15 * frac
        return Placement(ctx=ctx, gpu_layers=layers if frac > 0 else 0,
                         ram_gb=round(ram, 3), vram_gb=round(foot * frac, 3))

    def choose_context(self, spec: ModelSpec, needed_tokens: int, limit_gb: float,
                       vram_free_gb: float) -> Placement | None:
        """Smallest context >= needed that fits; else the largest that fits; else None."""
        fitting = [self.placement(spec, c, vram_free_gb) for c in self.ctx_sizes]
        fitting = [p for p in fitting if p.ram_gb <= limit_gb]
        if not fitting:
            return None
        enough = [p for p in fitting if p.ctx >= needed_tokens]
        return enough[0] if enough else fitting[-1]

    # --- costs ---------------------------------------------------------------
    def record_load(self, name: str, seconds: float):
        self.load_history.setdefault(name, []).append(seconds)

    def load_cost_s(self, spec: ModelSpec) -> float:
        hist = self.load_history.get(spec.name)
        return sum(hist) / len(hist) if hist else spec.size_gb / DISK_GBPS + 1.0

    @staticmethod
    def latency_cost(spec: ModelSpec) -> float:
        return spec.size_gb  # bigger models generate more slowly

    # --- selection -----------------------------------------------------------
    def select(self, task: str, loaded: set[str], needed_tokens: int = 2048,
               vram_free_gb: float | None = None, allowed: list[str] | None = None) -> Decision:
        vram = self.hw.vram_free_gb if vram_free_gb is None else vram_free_gb
        total = self.total_budget_gb()
        cands = []
        for name, spec in self.specs.items():
            if allowed and name not in allowed:
                continue
            suit = float(spec.suitability.get(task, 0.0))
            if suit <= 0:
                continue
            p = self.choose_context(spec, needed_tokens, total, vram)
            row = {"model": name, "suitability": suit, "feasible": p is not None}
            if p is None:
                row["reason"] = f"needs >{total:.2f} GB even at smallest context"
                cands.append(row)
                continue
            is_loaded = name in loaded
            score = (suit - self.w_mem * p.ram_gb
                     - (0 if is_loaded else self.w_load * self.load_cost_s(spec))
                     - self.w_lat * self.latency_cost(spec))
            row.update(score=round(score, 4), ram_gb=p.ram_gb, ctx=p.ctx, loaded=is_loaded)
            cands.append((row, p))
        feasible = [c for c in cands if isinstance(c, tuple)]
        rows = [c[0] if isinstance(c, tuple) else c for c in cands]
        if not feasible:
            raise MemoryError(f"no model for task '{task}' fits in {total:.2f} GB: {rows}")
        row, p = max(feasible, key=lambda c: c[0]["score"])
        return Decision(model=row["model"], task=task, score=row["score"], placement=p,
                        loaded=row["loaded"], candidates=rows)
