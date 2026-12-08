"""Local vector database: numpy matrix + JSONL metadata, cosine similarity search.

Kept deliberately small (no server, no extra RAM-hungry dependency) so it can stay
resident next to one active model on an 8 GB machine.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, path: Path, namespace: str = "text"):
        self.dir = Path(path) / namespace
        self.dir.mkdir(parents=True, exist_ok=True)
        self._vec_path = self.dir / "vectors.npy"
        self._meta_path = self.dir / "meta.jsonl"
        self._lock = threading.Lock()
        self.vectors: np.ndarray | None = None
        self.meta: list[dict] = []
        self.ids: set[str] = set()
        self._load()

    def _load(self):
        if self._vec_path.exists() and self._meta_path.exists():
            self.vectors = np.load(self._vec_path)
            self.meta = [json.loads(l) for l in self._meta_path.read_text().splitlines() if l]
            self.ids = {m["id"] for m in self.meta}
            if len(self.meta) != len(self.vectors):  # corrupted / partial write
                self.vectors, self.meta, self.ids = None, [], set()

    def __len__(self):
        return len(self.meta)

    @property
    def dim(self) -> int | None:
        return None if self.vectors is None else self.vectors.shape[1]

    def has(self, item_id: str) -> bool:
        return item_id in self.ids

    def add(self, vectors: np.ndarray, metas: list[dict]):
        if len(metas) == 0:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        with self._lock:
            if self.vectors is not None and vectors.shape[1] != self.vectors.shape[1]:
                raise ValueError(f"embedding dim {vectors.shape[1]} != index dim "
                                 f"{self.vectors.shape[1]}; clear the index after changing "
                                 f"embedding models")
            keep = [i for i, m in enumerate(metas) if m["id"] not in self.ids]
            if not keep:
                return
            vectors, metas = vectors[keep], [metas[i] for i in keep]
            self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
            self.meta.extend(metas)
            self.ids.update(m["id"] for m in metas)
            np.save(self._vec_path, self.vectors)
            with open(self._meta_path, "a") as f:
                for m in metas:
                    f.write(json.dumps(m) + "\n")

    def search(self, query: np.ndarray, k: int = 5, where: dict | None = None) -> list[dict]:
        if self.vectors is None or not len(self.meta):
            return []
        q = np.asarray(query, dtype=np.float32).ravel()
        q = q / max(np.linalg.norm(q), 1e-9)
        scores = self.vectors @ q
        order = np.argsort(-scores)
        out = []
        for i in order:
            m = self.meta[i]
            if where and any(m.get(k2) != v for k2, v in where.items()):
                continue
            out.append({**m, "score": float(scores[i])})
            if len(out) >= k:
                break
        return out

    def clear(self):
        with self._lock:
            self.vectors, self.meta, self.ids = None, [], set()
            for p in (self._vec_path, self._meta_path):
                p.unlink(missing_ok=True)
