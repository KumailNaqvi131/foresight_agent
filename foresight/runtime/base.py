"""Inference runtime abstraction (section 19).

The orchestration layer only ever sees `LoadedModel`; which backend produced it
(llama.cpp, vLLM, OpenAI-compatible server, CLIP, stub) is an implementation detail.
"""
from __future__ import annotations

import base64
import mimetypes
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import ModelSpec


@dataclass
class GenResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BackendUnavailable(RuntimeError):
    pass


class LoadedModel(ABC):
    def __init__(self, spec: ModelSpec, ctx: int, gpu_layers: int, backend: str):
        self.spec = spec
        self.ctx = ctx
        self.gpu_layers = gpu_layers
        self.backend = backend

    @property
    def name(self) -> str:
        return self.spec.name

    def chat(self, messages: list[dict], *, max_tokens: int = 512, temperature: float = 0.2,
             images: list[str] | None = None, json_mode: bool = False,
             task: str | None = None) -> GenResult:
        raise NotImplementedError(f"{self.spec.name} ({self.backend}) does not support chat")

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError(f"{self.spec.name} ({self.backend}) does not support embeddings")

    def embed_images(self, paths: list[str]) -> np.ndarray:
        raise NotImplementedError(f"{self.spec.name} ({self.backend}) does not embed images")

    def pid(self) -> int | None:
        """PID of a separate runtime process, if any (used for memory measurement)."""
        return None

    @abstractmethod
    def close(self) -> None: ...


class Backend(ABC):
    name: str = "base"

    def __init__(self, cfg, models_dir: Path, log_dir: Path):
        self.cfg = cfg
        self.models_dir = models_dir
        self.log_dir = log_dir

    @abstractmethod
    def check(self, spec: ModelSpec) -> None:
        """Raise BackendUnavailable if this spec cannot be loaded right now."""

    @abstractmethod
    def load(self, spec: ModelSpec, ctx: int, gpu_layers: int) -> LoadedModel: ...


def image_data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def attach_images(messages: list[dict], images: list[str] | None) -> list[dict]:
    """Return OpenAI-style messages with images added to the last user message."""
    if not images:
        return messages
    msgs = [dict(m) for m in messages]
    for m in reversed(msgs):
        if m["role"] == "user":
            parts = [{"type": "text", "text": m["content"]}]
            parts += [{"type": "image_url", "image_url": {"url": image_data_url(p)}} for p in images]
            m["content"] = parts
            break
    return msgs
