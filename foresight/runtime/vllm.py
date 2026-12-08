"""vLLM backend (section 21) and a generic OpenAI-compatible backend.

vLLM can either be attached to (an already-running server at `base_url`) or spawned
per model with `vllm serve` so it takes part in dynamic loading/unloading.
"""
from __future__ import annotations

import shutil

import httpx

from .base import Backend, BackendUnavailable
from .openai_compat import OpenAICompatModel
from .process import ServerProcess, free_port


class _SpawnedModel(OpenAICompatModel):
    def __init__(self, *a, server: ServerProcess, **kw):
        super().__init__(*a, **kw)
        self.server = server

    def pid(self):
        return self.server.pid

    def close(self):
        super().close()
        self.server.stop()


def _probe(base_url: str):
    try:
        httpx.get(base_url.rstrip("/") + "/models", timeout=3).raise_for_status()
    except httpx.HTTPError as e:
        raise BackendUnavailable(f"no OpenAI-compatible server at {base_url}: {e}") from e


class VLLMBackend(Backend):
    name = "vllm"

    def check(self, spec):
        if self.cfg.get("spawn"):
            if not shutil.which(self.cfg.get("binary", "vllm")):
                raise BackendUnavailable("vllm binary not found on PATH")
        else:
            _probe(self.cfg["base_url"])

    def load(self, spec, ctx, gpu_layers):
        self.check(spec)
        model_ref = spec.extra.get("vllm_model", spec.file)
        if not self.cfg.get("spawn"):
            return OpenAICompatModel(spec, ctx, gpu_layers, self.name,
                                     base_url=self.cfg["base_url"], model_id=model_ref)
        host = "127.0.0.1"
        port = free_port(int(self.cfg.get("port_base", 8700)), host)
        p = spec.path(self.models_dir)
        cmd = [shutil.which(self.cfg.get("binary", "vllm")), "serve",
               str(p) if p.exists() else model_ref,
               "--host", host, "--port", str(port), "--max-model-len", str(ctx),
               "--served-model-name", spec.name,
               "--gpu-memory-utilization", str(self.cfg.get("gpu_memory_utilization", 0.85))]
        if spec.embedding:
            cmd += ["--task", "embed"]
        server = ServerProcess(cmd, self.log_dir / f"vllm-{spec.name}.log",
                               f"http://{host}:{port}/health",
                               float(self.cfg.get("startup_timeout_s", 600)))
        return _SpawnedModel(spec, ctx, gpu_layers, self.name,
                             base_url=f"http://{host}:{port}/v1", model_id=spec.name,
                             server=server)


class OpenAIBackend(Backend):
    """Any external OpenAI-compatible endpoint; the agent does not manage its memory."""
    name = "openai"

    def check(self, spec):
        _probe(self.cfg["base_url"])

    def load(self, spec, ctx, gpu_layers):
        self.check(spec)
        return OpenAICompatModel(spec, ctx, gpu_layers, self.name,
                                 base_url=self.cfg["base_url"],
                                 model_id=spec.extra.get("api_model", spec.file),
                                 api_key=self.cfg.get("api_key", "none"))
