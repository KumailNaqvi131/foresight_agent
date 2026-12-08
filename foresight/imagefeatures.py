"""Lightweight, model-free image features (used by the stub ViT/VLM and the vision tools)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageFilter
except ImportError:  # pragma: no cover
    Image = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}

_COLOR_NAMES = {
    "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128),
    "red": (220, 40, 40), "green": (40, 160, 60), "blue": (40, 80, 220),
    "yellow": (230, 210, 40), "orange": (240, 140, 30), "purple": (130, 50, 160),
    "brown": (120, 80, 40), "light gray": (210, 210, 210), "dark blue": (20, 30, 90),
}


def _require_pil():
    if Image is None:
        raise RuntimeError("Pillow is required for image features (pip install pillow)")


def _nearest_color(rgb) -> str:
    return min(_COLOR_NAMES, key=lambda n: sum((a - b) ** 2 for a, b in zip(rgb, _COLOR_NAMES[n])))


def describe_image(path: str | Path) -> dict:
    _require_pil()
    img = Image.open(path)
    w, h = img.size
    rgb = img.convert("RGB")
    small = np.asarray(rgb.resize((128, 128)), dtype=np.float32)
    gray = np.asarray(rgb.convert("L").resize((256, 256)), dtype=np.float32)
    edges = np.asarray(rgb.convert("L").resize((256, 256)).filter(ImageFilter.FIND_EDGES),
                       dtype=np.float32)

    quant = (small // 32).astype(int).reshape(-1, 3)
    keys, counts = np.unique(quant, axis=0, return_counts=True)
    order = np.argsort(-counts)[:5]
    dominant = []
    for i in order:
        c = tuple(int(v * 32 + 16) for v in keys[i])
        dominant.append({"color": _nearest_color(c), "share": round(float(counts[i] / counts.sum()), 3)})

    brightness = float(gray.mean() / 255)
    edge_density = float((edges > 40).mean())
    saturation = float(np.asarray(rgb.convert("HSV").resize((128, 128)))[..., 1].mean() / 255)
    white_share = float(((small > 225).all(axis=-1)).mean())
    n_colors = int((counts / counts.sum() > 0.01).sum())

    # Saturation of the non-background pixels: charts have coloured series on white.
    hsv = np.asarray(rgb.convert("HSV").resize((128, 128)), dtype=np.float32)
    fg = ~((small > 225).all(axis=-1))
    fg_sat = float(hsv[..., 1][fg].mean() / 255) if fg.any() else 0.0
    colored_fg = float(((hsv[..., 1] > 80) & fg).mean())

    # Crude content-type guess: charts/diagrams/documents are mostly white with few colors.
    if white_share > 0.55 and n_colors <= 12:
        kind = ("chart, graph or diagram" if colored_fg > 0.005 or fg_sat > 0.25
                else "document or text scan")
    elif white_share > 0.3 and edge_density > 0.08:
        kind = "screenshot or figure"
    else:
        kind = "photograph or natural image"

    return {
        "path": str(path), "width": w, "height": h, "mode": img.mode,
        "aspect_ratio": round(w / h, 3) if h else None,
        "brightness": round(brightness, 3), "saturation": round(saturation, 3),
        "edge_density": round(edge_density, 3), "white_background_share": round(white_share, 3),
        "distinct_colors": n_colors, "dominant_colors": dominant, "likely_content": kind,
    }


def image_feature_vector(path: str | Path, dim: int = 512) -> np.ndarray:
    """Deterministic visual embedding: color histogram + downsampled luminance + edges."""
    _require_pil()
    rgb = Image.open(path).convert("RGB")
    arr = np.asarray(rgb.resize((64, 64)), dtype=np.float32) / 255
    hist = np.concatenate([np.histogram(arr[..., c], bins=16, range=(0, 1))[0] for c in range(3)])
    lum = np.asarray(rgb.convert("L").resize((16, 16)), dtype=np.float32).ravel() / 255
    edges = np.asarray(rgb.convert("L").resize((16, 16)).filter(ImageFilter.FIND_EDGES),
                       dtype=np.float32).ravel() / 255
    v = np.concatenate([hist / max(hist.sum(), 1), lum - lum.mean(), edges])
    out = np.zeros(dim, dtype=np.float32)
    out[: min(dim, len(v))] = v[:dim]
    return out / max(np.linalg.norm(out), 1e-9)


def ocr(path: str | Path) -> str:
    """OCR via pytesseract if installed; otherwise raises."""
    try:
        import pytesseract
    except ImportError as e:
        raise RuntimeError("OCR requires pytesseract + tesseract, or use the VLM") from e
    _require_pil()
    return pytesseract.image_to_string(Image.open(path))
