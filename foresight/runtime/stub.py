"""Offline stub backend.

Runs every model role without weights so the full pipeline (scheduling, eviction,
tools, retrieval, verification, reporting) can be exercised and tested anywhere.
Its outputs are extractive/heuristic, which also makes it a useful *baseline* in
experiments. Memory is *simulated*: the scheduler accounts for the spec's size_gb
exactly as it would for a real model.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from .. import textutil as tu
from ..imagefeatures import describe_image, image_feature_vector
from .base import Backend, GenResult, LoadedModel

EMBED_DIM = 384


def section(text: str, name: str) -> str:
    m = re.search(rf"^{name}:\s*\n?(.*?)(?=^\s*[A-Z][A-Z _]+:\s*$|\Z)", text, re.S | re.M)
    return m.group(1).strip() if m else ""


def evidence_items(text: str) -> list[tuple[str, str]]:
    """Parse '[n] (source) text' lines from an EVIDENCE section."""
    ev = section(text, "EVIDENCE")
    items = re.findall(r"^\[(\w+)\]\s*(.*?)(?=^\[\w+\]|\Z)", ev, re.S | re.M)
    return [(i, t.strip()) for i, t in items]


def hash_embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Feature-hashed bag of unigrams + bigrams, L2-normalised."""
    v = np.zeros(dim, dtype=np.float32)
    toks = tu.content_words(text)
    feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    for f in feats:
        h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
        v[h % dim] += 1.0 if (h >> 63) == 0 else -1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class StubModel(LoadedModel):
    def chat(self, messages, *, max_tokens=512, temperature=0.2, images=None,
             json_mode=False, task=None) -> GenResult:
        prompt = "\n".join(m["content"] if isinstance(m["content"], str) else "" for m in messages)
        task = task or "synthesize"
        handler = getattr(self, f"_t_{task}", self._t_synthesize)
        text = handler(prompt, images or [])
        return GenResult(text=text, prompt_tokens=len(prompt) // 4,
                         completion_tokens=max(1, len(text) // 4))

    # --- task handlers ------------------------------------------------------
    def _t_plan(self, prompt, images):
        from ..orchestrator.planner import rule_based_plan
        m = re.search(r"<<INPUT_JSON>>(.*?)<<END>>", prompt, re.S)
        info = json.loads(m.group(1)) if m else {"question": prompt, "inputs": []}
        return json.dumps(rule_based_plan(info["question"], info.get("inputs", []),
                                          info.get("network", True)))

    def _t_synthesize(self, prompt, images):
        question = section(prompt, "QUESTION") or prompt[-500:]
        scored = []
        for cid, text in evidence_items(prompt):
            for s in tu.sentences(text) or [text]:
                scored.append((tu.overlap(question, s), cid, s))
        scored.sort(key=lambda x: -x[0])
        picked, seen = [], set()
        for score, cid, s in scored:
            key = s[:80]
            if score <= 0 or key in seen:
                continue
            seen.add(key)
            picked.append(f"{tu.truncate(s, 400)} [{cid}]")
            if len(picked) >= 6:
                break
        parts = ["## Analysis"]
        if picked:
            parts.append("Based on the retrieved evidence:\n\n" + "\n".join(f"- {p}" for p in picked))
        else:
            parts.append("The available sources contain no passages that directly address the question.")
        for extra in ("VISUAL FINDINGS", "DATA ANALYSIS"):
            body = section(prompt, extra)
            if body:
                parts.append(f"{extra.title()}: {tu.truncate(body, 600)}")
        cited = sorted({cid for sc, cid, _s in scored[:6] if sc > 0}, key=lambda c: (len(c), c))
        parts.append("## Conclusion\n\n" + (
            f"The most relevant evidence comes from {', '.join(f'[{c}]' for c in cited)}; "
            f"see the analysis above for the extracted points." if cited else
            "The evidence is insufficient to answer the question."))
        parts.append("(Answer produced by the offline extractive stub model.)")
        return "\n\n".join(parts)

    _t_summarize = _t_synthesize
    _t_reason = _t_synthesize

    def _t_claims(self, prompt, images):
        answer = section(prompt, "ANSWER")
        claims = []
        for line in answer.splitlines():
            line = re.sub(r"^[-*\d\.\)\s]+", "", line).strip()
            if (len(line) > 30 and not line.startswith(("(", "#")) and not line.endswith(":")
                    and not re.match(r"(Visual Findings|Data Analysis|Based on)\b", line)):
                line = re.sub(r"\s*\[\w+\]\s*$", "", line)
                claims.append(line)
        return json.dumps({"claims": claims[:8]})

    def _t_verify(self, prompt, images):
        claim = section(prompt, "CLAIM")
        best = (0.0, None, "")
        for cid, text in evidence_items(prompt):
            for s in tu.sentences(text) or [text]:
                o = tu.overlap(claim, s)
                if o > best[0]:
                    best = (o, cid, s)
        score, cid, sent = best
        if score >= 0.6 and tu.has_negation(claim) != tu.has_negation(sent):
            verdict, reason = "contradictory", "closest evidence has opposite polarity"
        elif score >= 0.5:
            verdict, reason = "supported", f"{score:.0%} of the claim's key terms appear in evidence"
        else:
            verdict, reason = "unsupported", f"best evidence overlap only {score:.0%}"
        return json.dumps({"verdict": verdict, "evidence": [cid] if cid and score > 0 else [],
                           "confidence": round(score, 2), "reason": reason})

    def _t_vision(self, prompt, images):
        out = []
        for p in images:
            try:
                d = describe_image(p)
            except Exception as e:  # noqa: BLE001
                out.append(f"Image could not be read ({e})")
                continue
            colors = ", ".join(f"{c['color']} ({c['share']:.0%})" for c in d["dominant_colors"][:3])
            out.append(f"{d['width']}x{d['height']} image, most likely a {d['likely_content']}. "
                       f"Dominant colours: {colors}. Brightness {d['brightness']:.2f}, "
                       f"edge density {d['edge_density']:.2f}. (Stub VLM: pixel statistics only; "
                       f"load a real VLM to read text, axes or trends.)")
        return "\n".join(out) or "No image was provided."

    def _t_code(self, prompt, images):
        return ("```python\nimport pandas as pd\n\ndf = pd.read_csv('data.csv')\n"
                "print(df.describe())\nprint(df.corr(numeric_only=True))\n```\n"
                "(Template produced by the offline stub coder.)")

    def _t_route(self, prompt, images):
        return json.dumps({"task": "reason"})

    # --- embeddings ---------------------------------------------------------
    def embed(self, texts):
        return np.stack([hash_embed(t) for t in texts]) if texts else np.zeros((0, EMBED_DIM))

    def embed_images(self, paths):
        return np.stack([image_feature_vector(p) for p in paths])

    def close(self):
        pass


class StubBackend(Backend):
    name = "stub"

    def check(self, spec):
        return None

    def load(self, spec, ctx, gpu_layers):
        return StubModel(spec, ctx, 0, self.name)
