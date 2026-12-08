"""Knowledge layer: documents -> chunks -> embedding model -> vector DB (model 6, section 12)."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from .ingest import Chunk, Document, chunk_document, discover, extract
from .manager import ModelManager
from .vectordb import VectorStore

log = logging.getLogger(__name__)


def _ns(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", name)


class KnowledgeBase:
    def __init__(self, manager: ModelManager, embed_model: str = "embedder",
                 image_model: str = "vit"):
        self.manager = manager
        self.embed_model = embed_model
        self.image_model = image_model
        r = manager.cfg.retrieval
        self.chunk_size, self.chunk_overlap, self.top_k = r["chunk_size"], r["chunk_overlap"], r["top_k"]
        self.documents: dict[str, Document] = {}
        root = manager.cfg.data_dir / "index"
        # Separate index per embedding model+backend: vectors from different models don't mix.
        tspec = manager.specs[embed_model]
        ispec = manager.specs.get(image_model)
        self.text_index = VectorStore(root, _ns(f"text-{embed_model}-{manager.backend_for(tspec)}"))
        self.image_index = VectorStore(root, _ns(
            f"image-{image_model}-{manager.backend_for(ispec)}")) if ispec else None

    # --- ingestion ---------------------------------------------------------------
    def add_paths(self, paths: list[str | Path]) -> list[Document]:
        docs = []
        for f in discover(paths):
            try:
                doc = extract(f)
            except Exception as e:  # noqa: BLE001
                log.warning("could not extract %s: %s", f, e)
                self.manager.metrics.record("extract_error", path=str(f), error=str(e))
                continue
            self.documents[doc.id] = doc
            docs.append(doc)
        self.index_documents([d for d in docs if d.kind != "image"])
        self.index_images([d for d in docs if d.kind == "image"])
        return docs

    def add_text(self, text: str, source: str, locator: str = "body") -> int:
        doc = Document(source, "document", text=text, pages=[(locator, text)])
        self.documents[doc.id] = doc
        return self.index_documents([doc])

    def index_documents(self, docs: list[Document]) -> int:
        chunks: list[Chunk] = []
        for d in docs:
            chunks += [c for c in chunk_document(d, self.chunk_size, self.chunk_overlap)
                       if not self.text_index.has(c.id)]
        if not chunks:
            return 0
        with self.manager.metrics.timer("index_text", chunks=len(chunks)):
            with self.manager.use(self.embed_model) as emb:
                vecs = emb.embed([c.text for c in chunks])
        self.text_index.add(vecs, [{"id": c.id, "doc_id": c.doc_id, "source": c.source,
                                    "locator": c.locator, "text": c.text} for c in chunks])
        return len(chunks)

    def index_images(self, docs: list[Document]) -> int:
        if not docs or self.image_index is None:
            return 0
        todo = [d for d in docs if not self.image_index.has(d.id)]
        if not todo:
            return 0
        with self.manager.use(self.image_model) as vit:
            vecs = vit.embed_images([d.path for d in todo])
        self.image_index.add(vecs, [{"id": d.id, "source": d.path} for d in todo])
        return len(todo)

    # --- retrieval -----------------------------------------------------------------
    def search(self, query: str, k: int | None = None, source: str | None = None) -> list[dict]:
        k = k or self.top_k
        with self.manager.metrics.timer("retrieve", k=k) as info:
            with self.manager.use(self.embed_model) as emb:
                q = emb.embed([query])[0]
            where = {"source": source} if source else None
            hits = self.text_index.search(q, k * 2, where)
            hits = _dedupe(hits)[:k]
            info["top_score"] = round(hits[0]["score"], 4) if hits else None
        return hits

    def similar_images(self, path: str, k: int = 5) -> list[dict]:
        if self.image_index is None:
            return []
        with self.manager.use(self.image_model) as vit:
            q = vit.embed_images([path])[0]
        return [h for h in self.image_index.search(q, k + 1) if h["source"] != str(path)][:k]

    def stats(self) -> dict:
        return {"documents": len(self.documents), "text_chunks": len(self.text_index),
                "images": len(self.image_index) if self.image_index else 0}


def _dedupe(hits: list[dict]) -> list[dict]:
    out, seen = [], set()
    for h in hits:
        key = (h["source"], h["text"][:120])
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
