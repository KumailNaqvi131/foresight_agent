"""Configuration loading: default TOML merged with an optional user TOML."""
from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).with_name("default_config.toml")


@dataclass
class ModelSpec:
    name: str
    role: str
    backend: str
    file: str
    size_gb: float
    kv_mb_per_1k: float = 32.0
    n_layers: int = 32
    suitability: dict[str, float] = field(default_factory=dict)
    mmproj: str | None = None
    hf_repo: str | None = None
    embedding: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def path(self, models_dir: Path) -> Path:
        p = Path(self.file)
        return p if p.is_absolute() else models_dir / p

    def mmproj_path(self, models_dir: Path) -> Path | None:
        if not self.mmproj:
            return None
        p = Path(self.mmproj)
        return p if p.is_absolute() else models_dir / p

    def kv_gb(self, ctx: int) -> float:
        return self.kv_mb_per_1k * (ctx / 1024) / 1024

    def footprint_gb(self, ctx: int) -> float:
        """Estimated resident memory: weights + KV cache + ~10% runtime overhead."""
        return self.size_gb * 1.1 + self.kv_gb(ctx)


_SPEC_KEYS = {"role", "backend", "file", "size_gb", "kv_mb_per_1k", "n_layers",
              "suitability", "mmproj", "hf_repo", "embedding"}


@dataclass
class Config:
    raw: dict[str, Any]
    base_dir: Path

    @property
    def system(self) -> dict[str, Any]:
        return self.raw["system"]

    @property
    def scheduler(self) -> dict[str, Any]:
        return self.raw["scheduler"]

    @property
    def retrieval(self) -> dict[str, Any]:
        return self.raw["retrieval"]

    def runtime(self, name: str) -> dict[str, Any]:
        return self.raw.get("runtime", {}).get(name, {})

    @property
    def models_dir(self) -> Path:
        return self._resolve(self.system["models_dir"])

    @property
    def data_dir(self) -> Path:
        d = self._resolve(self.system["data_dir"])
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _resolve(self, p: str) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else self.base_dir / path

    def model_specs(self) -> dict[str, ModelSpec]:
        specs = {}
        for name, m in self.raw.get("models", {}).items():
            known = {k: v for k, v in m.items() if k in _SPEC_KEYS}
            extra = {k: v for k, v in m.items() if k not in _SPEC_KEYS}
            specs[name] = ModelSpec(name=name, extra=extra, **known)
        return specs


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    raw = tomllib.loads(DEFAULT_CONFIG_PATH.read_text())
    base_dir = Path.cwd()
    if path is None and Path("agent.toml").exists():
        path = "agent.toml"
    if path is not None:
        p = Path(path)
        raw = _deep_merge(raw, tomllib.loads(p.read_text()))
        base_dir = p.resolve().parent
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config(raw=raw, base_dir=base_dir)
