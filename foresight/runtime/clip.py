"""ViT-style vision encoder (model 5) via Hugging Face CLIP. Optional: needs torch + transformers."""
from __future__ import annotations

import numpy as np

from .base import Backend, BackendUnavailable, LoadedModel


class CLIPModelWrapper(LoadedModel):
    def __init__(self, spec, ctx, gpu_layers, model, processor, device):
        super().__init__(spec, ctx, gpu_layers, "hf_clip")
        self.model, self.processor, self.device = model, processor, device

    def embed_images(self, paths):
        import torch
        from PIL import Image
        imgs = [Image.open(p).convert("RGB") for p in paths]
        with torch.no_grad():
            inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    def embed(self, texts):
        import torch
        with torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True,
                                    truncation=True).to(self.device)
            feats = self.model.get_text_features(**inputs)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    def close(self):
        import gc
        del self.model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class CLIPBackend(Backend):
    name = "hf_clip"

    def check(self, spec):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as e:
            raise BackendUnavailable("hf_clip needs `pip install torch transformers`") from e

    def load(self, spec, ctx, gpu_layers):
        self.check(spec)
        import torch
        from transformers import CLIPModel, CLIPProcessor
        device = "cuda" if gpu_layers > 0 and torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(spec.file).to(device).eval()
        processor = CLIPProcessor.from_pretrained(spec.file)
        return CLIPModelWrapper(spec, ctx, gpu_layers, model, processor, device)
