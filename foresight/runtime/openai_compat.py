"""Client for OpenAI-compatible HTTP servers (llama-server, vLLM, Ollama, LM Studio)."""
from __future__ import annotations

import httpx
import numpy as np

from .base import GenResult, LoadedModel, attach_images


class OpenAICompatModel(LoadedModel):
    def __init__(self, spec, ctx, gpu_layers, backend, base_url: str, model_id: str,
                 api_key: str = "none", timeout: float = 600):
        super().__init__(spec, ctx, gpu_layers, backend)
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.http = httpx.Client(timeout=timeout,
                                 headers={"Authorization": f"Bearer {api_key}"})

    def chat(self, messages, *, max_tokens=512, temperature=0.2, images=None,
             json_mode=False, task=None) -> GenResult:
        body = {
            "model": self.model_id,
            "messages": attach_images(messages, images),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = self.http.post(f"{self.base_url}/chat/completions", json=body)
        if r.status_code >= 400 and json_mode:
            # Some servers reject response_format; retry without it.
            body.pop("response_format")
            r = self.http.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        return GenResult(
            text=data["choices"][0]["message"].get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), 32):
            r = self.http.post(f"{self.base_url}/embeddings",
                               json={"model": self.model_id, "input": texts[i:i + 32]})
            r.raise_for_status()
            items = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in items)
        arr = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-9)

    def close(self):
        self.http.close()
