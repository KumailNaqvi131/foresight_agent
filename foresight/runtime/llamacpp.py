"""llama.cpp backend (section 20): one `llama-server` process per loaded model.

Loading a model = starting a server on a free port; unloading = stopping it, which
returns all of its RAM/VRAM to the OS. GGUF weights stay on disk between uses.
"""
from __future__ import annotations

import shutil

from .base import Backend, BackendUnavailable
from .openai_compat import OpenAICompatModel
from .process import ServerProcess, free_port


class LlamaCppModel(OpenAICompatModel):
    def __init__(self, *a, server: ServerProcess, **kw):
        super().__init__(*a, **kw)
        self.server = server

    def pid(self):
        return self.server.pid

    def close(self):
        super().close()
        self.server.stop()


class LlamaCppBackend(Backend):
    name = "llamacpp"

    def _binary(self) -> str:
        b = self.cfg.get("server_binary", "llama-server")
        found = shutil.which(b)
        if not found:
            raise BackendUnavailable(f"llama.cpp server binary '{b}' not found on PATH")
        return found

    def check(self, spec):
        self._binary()
        if not spec.path(self.models_dir).exists():
            raise BackendUnavailable(f"model file missing: {spec.path(self.models_dir)}")
        mm = spec.mmproj_path(self.models_dir)
        if mm and not mm.exists():
            raise BackendUnavailable(f"mmproj file missing: {mm}")

    def load(self, spec, ctx, gpu_layers):
        self.check(spec)
        host = self.cfg.get("host", "127.0.0.1")
        port = free_port(int(self.cfg.get("port_base", 8600)), host)
        cmd = [self._binary(), "-m", str(spec.path(self.models_dir)),
               "--host", host, "--port", str(port), "-c", str(ctx),
               "-ngl", str(gpu_layers)]
        if spec.embedding:
            cmd += ["--embedding", "--pooling", spec.extra.get("pooling", "cls")]
        mm = spec.mmproj_path(self.models_dir)
        if mm:
            cmd += ["--mmproj", str(mm)]
        cmd += [str(a) for a in self.cfg.get("extra_args", [])]
        cmd += [str(a) for a in spec.extra.get("extra_args", [])]
        server = ServerProcess(cmd, self.log_dir / f"llamacpp-{spec.name}.log",
                               f"http://{host}:{port}/health",
                               float(self.cfg.get("startup_timeout_s", 180)))
        return LlamaCppModel(spec, ctx, gpu_layers, self.name,
                             base_url=f"http://{host}:{port}/v1", model_id=spec.name,
                             server=server)
