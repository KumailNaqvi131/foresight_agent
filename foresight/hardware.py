"""Hardware detection (section 22) and the background resource monitor (section 16)."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field

import psutil

GB = 1024 ** 3


@dataclass
class GPUInfo:
    name: str
    vram_total_gb: float
    vram_free_gb: float


@dataclass
class HardwareInfo:
    ram_total_gb: float
    ram_available_gb: float
    cpu: str
    cpu_cores: int
    gpus: list[GPUInfo] = field(default_factory=list)
    storage_free_gb: float = 0.0
    os: str = ""

    @property
    def vram_total_gb(self) -> float:
        return sum(g.vram_total_gb for g in self.gpus)

    @property
    def vram_free_gb(self) -> float:
        return sum(g.vram_free_gb for g in self.gpus)

    def recommended_max_model_gb(self, reserve_gb: float = 1.5) -> float:
        """Largest single model (weights + overhead) that fits safely in RAM."""
        return max(0.0, round((self.ram_available_gb - reserve_gb) / 1.25, 2))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["recommended_max_model_gb"] = self.recommended_max_model_gb()
        return d

    def report(self) -> str:
        gpu = ", ".join(f"{g.name} ({g.vram_total_gb:.1f} GB, {g.vram_free_gb:.1f} free)"
                        for g in self.gpus) or "none detected"
        return "\n".join([
            "Hardware Information",
            f"  RAM:            {self.ram_total_gb:.1f} GB",
            f"  CPU:            {self.cpu} ({self.cpu_cores} threads)",
            f"  GPU:            {gpu}",
            f"  VRAM:           {self.vram_total_gb:.1f} GB",
            f"  Storage free:   {self.storage_free_gb:.1f} GB",
            f"  Available RAM:  {self.ram_available_gb:.1f} GB",
            f"  Recommended maximum model: ~{self.recommended_max_model_gb():.1f} GB "
            f"(≈ {_param_hint(self.recommended_max_model_gb())} at Q4)",
        ])


def _param_hint(gb: float) -> str:
    # Q4_K_M is roughly 0.6 GB per billion parameters.
    return f"{gb / 0.6:.0f}B params" if gb > 0 else "none"


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def query_gpus() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            try:
                gpus.append(GPUInfo(parts[0], float(parts[1]) / 1024, float(parts[2]) / 1024))
            except ValueError:
                continue
    return gpus


def detect_hardware(path: str = ".") -> HardwareInfo:
    vm = psutil.virtual_memory()
    return HardwareInfo(
        ram_total_gb=vm.total / GB,
        ram_available_gb=vm.available / GB,
        cpu=_cpu_name(),
        cpu_cores=os.cpu_count() or 1,
        gpus=query_gpus(),
        storage_free_gb=shutil.disk_usage(path).free / GB,
        os=f"{platform.system()} {platform.release()}",
    )


def available_ram_gb() -> float:
    return psutil.virtual_memory().available / GB


class ResourceMonitor:
    """Samples system RAM, this process tree's RSS and GPU memory in the background.

    Child processes (llama-server, vllm) are included in the RSS so that the cost of
    models loaded in separate runtime processes is captured.
    """

    def __init__(self, interval_s: float = 0.5, track_gpu: bool = True):
        self.interval_s = interval_s
        self.track_gpu = track_gpu and bool(shutil.which("nvidia-smi"))
        self.samples: list[dict] = []
        self.peak_rss_gb = 0.0
        self.peak_gpu_used_gb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()
        self._gpu_baseline = None

    def tree_rss_gb(self) -> float:
        total = 0
        try:
            procs = [self._proc] + self._proc.children(recursive=True)
        except psutil.Error:
            procs = [self._proc]
        for p in procs:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total / GB

    def gpu_used_gb(self) -> float:
        gpus = query_gpus() if self.track_gpu else []
        return sum(g.vram_total_gb - g.vram_free_gb for g in gpus)

    def sample(self) -> dict:
        s = {
            "t": time.time(),
            "rss_gb": self.tree_rss_gb(),
            "sys_available_gb": available_ram_gb(),
        }
        if self.track_gpu:
            s["gpu_used_gb"] = self.gpu_used_gb()
            self.peak_gpu_used_gb = max(self.peak_gpu_used_gb, s["gpu_used_gb"])
        self.peak_rss_gb = max(self.peak_rss_gb, s["rss_gb"])
        self.samples.append(s)
        return s

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="resource-monitor")
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        self.sample()

    def summary(self) -> dict:
        return {
            "peak_rss_gb": round(self.peak_rss_gb, 3),
            "peak_gpu_used_gb": round(self.peak_gpu_used_gb, 3) if self.track_gpu else None,
            "min_sys_available_gb": round(min((s["sys_available_gb"] for s in self.samples),
                                              default=available_ram_gb()), 3),
            "samples": len(self.samples),
        }
