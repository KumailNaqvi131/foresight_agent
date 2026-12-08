"""Critic / verification stage (model 7).

Batched by model to avoid thrashing on a one-model-resident machine:
  1. critic extracts all claims          (critic loaded)
  2. retrieve evidence for every claim   (embedder loaded once)
  3. critic judges every claim           (critic loaded once)
"""
from __future__ import annotations

import logging
import re

from .. import textutil as tu
from . import prompts

log = logging.getLogger(__name__)

VERDICTS = ("supported", "unsupported", "contradictory")


def extract_claims(manager, answer: str, max_claims: int = 8) -> list[str]:
    try:
        with manager.for_task("verify") as critic:
            res = critic.chat([{"role": "system", "content": prompts.CLAIMS_SYSTEM},
                               {"role": "user", "content": prompts.CLAIMS_TEMPLATE.format(answer=answer)}],
                              task="claims", json_mode=True, max_tokens=700, temperature=0.0)
        data = tu.extract_json(res.text)
        claims = data.get("claims", data) if isinstance(data, dict) else data
        claims = [c.strip() for c in claims if isinstance(c, str) and len(c.strip()) > 10]
    except Exception as e:  # noqa: BLE001
        log.warning("claim extraction failed (%s); splitting sentences", e)
        claims = []
    if not claims:
        body = re.sub(r"^#+.*$", "", answer, flags=re.M)
        claims = [re.sub(r"\s*\[E\d+\]", "", s).strip() for s in tu.sentences(body)]
        claims = [c for c in claims if len(c) > 30 and not c.startswith("(")]
    return claims[:max_claims]


def judge(manager, claims: list[str], evidence_for: dict[int, list[dict]]) -> list[dict]:
    results = []
    with manager.for_task("verify") as critic:
        for i, claim in enumerate(claims):
            ev = evidence_for.get(i, [])
            prompt = prompts.CRITIC_TEMPLATE.format(
                claim=claim, evidence=prompts.format_evidence(ev, 3500))
            try:
                res = critic.chat([{"role": "system", "content": prompts.CRITIC_SYSTEM},
                                   {"role": "user", "content": prompt}],
                                  task="verify", json_mode=True, max_tokens=300, temperature=0.0)
                v = tu.extract_json(res.text)
                verdict = str(v.get("verdict", "unsupported")).lower().strip()
                if verdict not in VERDICTS:
                    verdict = "unsupported"
                results.append({"claim": claim, "verdict": verdict,
                                "evidence": [str(x) for x in v.get("evidence", [])][:5],
                                "confidence": _float(v.get("confidence")),
                                "reason": str(v.get("reason", ""))[:500]})
            except Exception as e:  # noqa: BLE001
                results.append({"claim": claim, "verdict": "unsupported", "evidence": [],
                                "confidence": None, "reason": f"critic error: {e}"})
    return results


def _float(x):
    try:
        return round(float(x), 2)
    except (TypeError, ValueError):
        return None


def summarize(verifications: list[dict]) -> dict:
    counts = {v: 0 for v in VERDICTS}
    for r in verifications:
        counts[r["verdict"]] += 1
    n = len(verifications)
    return {**counts, "total": n,
            "support_rate": round(counts["supported"] / n, 3) if n else None}
