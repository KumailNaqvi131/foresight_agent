"""Research planner (section 9, model 1): LLM planning with a rule-based fallback.

The LLM plan is validated and repaired so a weak 1-3B planner can never produce an
unexecutable plan.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from .. import textutil as tu
from . import prompts

log = logging.getLogger(__name__)

ACTIONS = ["ingest", "retrieve", "analyze_images", "analyze_data", "web_research", "code",
           "synthesize", "verify", "report"]

_WEB_WORDS = {"latest", "recent", "current", "today", "news", "online", "web", "internet",
              "state-of-the-art", "sota", "2024", "2025", "2026"}
_PAPER_WORDS = {"paper", "papers", "arxiv", "study", "studies", "literature", "publication"}
_CODE_WORDS = {"code", "script", "implement", "python", "function", "debug", "program",
               "algorithm", "compute", "simulate"}
_COMPARE_WORDS = {"compare", "comparison", "contrast", "differences", "versus", "vs", "each"}


def rule_based_plan(question: str, inputs: list[dict], allow_network: bool = True) -> dict:
    words = set(tu.words(question))
    docs = [i["path"] for i in inputs if i["kind"] == "document"]
    data = [i["path"] for i in inputs if i["kind"] == "data"]
    images = [i["path"] for i in inputs if i["kind"] == "image"]
    types, steps = [], []

    if docs or data:
        steps.append({"action": "ingest", "inputs": docs + data})
    if docs or data:
        types.append("document_analysis")
        compare = bool(words & _COMPARE_WORDS) and len(docs) > 1
        steps.append({"action": "retrieve", "queries": sub_questions(question),
                      "per_source": compare})
    if images:
        types.append("image_analysis")
        steps.append({"action": "analyze_images", "images": images, "question": question})
    if data:
        types.append("data_analysis")
        steps.append({"action": "analyze_data", "files": data})
    if allow_network and (not inputs or words & _WEB_WORDS):
        types.append("web_research")
        steps.append({"action": "web_research", "query": question,
                      "source": "papers" if words & _PAPER_WORDS else "web"})
    if words & _CODE_WORDS:
        types.append("coding")
        steps.append({"action": "code", "instruction": question})
    steps += [{"action": "synthesize"}, {"action": "verify"}, {"action": "report"}]
    return {"task_types": types or ["reasoning"], "sub_questions": sub_questions(question),
            "steps": steps, "planner": "rules"}


def sub_questions(question: str) -> list[str]:
    q = question.strip()
    parts = [p.strip(" ,.;") for p in re.split(r"\?\s+|;\s+|\band (?:also |then )?(?=identify|"
                                              r"determine|explain|list|summari[sz]e|compare|"
                                              r"evaluate|assess|describe)", q) if p.strip(" ,.;")]
    out = [q] + [p for p in parts if p != q and len(p) > 12]
    return out[:5]


def validate_plan(plan: dict, question: str, inputs: list[dict], allow_network: bool) -> dict:
    """Repair an LLM plan: known actions only, real paths only, mandatory stages present."""
    fallback = rule_based_plan(question, inputs, allow_network)
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        return fallback
    paths = {i["path"]: i["kind"] for i in inputs}
    by_name = {Path(p).name: p for p in paths}

    def fix_paths(lst, kinds):
        out = []
        for p in lst or []:
            p = by_name.get(Path(str(p)).name, p)
            if p in paths and paths[p] in kinds:
                out.append(p)
        return out

    steps = []
    for s in plan["steps"]:
        if not isinstance(s, dict) or s.get("action") not in ACTIONS:
            continue
        a = s["action"]
        if a == "ingest":
            s["inputs"] = fix_paths(s.get("inputs"), {"document", "data"}) or \
                [p for p, k in paths.items() if k in ("document", "data")]
            if not s["inputs"]:
                continue
        elif a == "analyze_images":
            s["images"] = fix_paths(s.get("images"), {"image"})
            if not s["images"]:
                continue
            s.setdefault("question", question)
        elif a == "analyze_data":
            s["files"] = fix_paths(s.get("files"), {"data"})
            if not s["files"]:
                continue
        elif a == "retrieve":
            qs = [q for q in s.get("queries", []) if isinstance(q, str) and q.strip()]
            s["queries"] = qs or [question]
            s["per_source"] = bool(s.get("per_source", False))
        elif a == "web_research":
            if not allow_network:
                continue
            s.setdefault("query", question)
            s["source"] = s.get("source") if s.get("source") in ("web", "papers") else "web"
        steps.append(s)

    acts = [s["action"] for s in steps]
    # Every input must be covered, even if the planner forgot it.
    for fs in fallback["steps"]:
        if fs["action"] in ("ingest", "retrieve", "analyze_images", "analyze_data") \
                and fs["action"] not in acts:
            steps.append(fs)
            acts.append(fs["action"])
    order = {a: i for i, a in enumerate(ACTIONS)}
    steps.sort(key=lambda s: order[s["action"]])
    for a in ("synthesize", "verify", "report"):
        if a not in acts:
            steps.append({"action": a})
    return {"task_types": plan.get("task_types") or fallback["task_types"],
            "sub_questions": plan.get("sub_questions") or fallback["sub_questions"],
            "steps": steps, "planner": "model"}


def make_plan(manager, question: str, inputs: list[dict], allow_network: bool = True,
              use_model: bool = True) -> dict:
    if not use_model:
        return rule_based_plan(question, inputs, allow_network)
    payload = json.dumps({"question": question,
                          "inputs": [{"path": i["path"], "kind": i["kind"]} for i in inputs],
                          "network": allow_network})
    try:
        with manager.for_task("plan") as planner:
            res = planner.chat([{"role": "system", "content": prompts.PLANNER_SYSTEM},
                                {"role": "user", "content": prompts.PLANNER_USER.format(payload=payload)}],
                               task="plan", json_mode=True, max_tokens=700, temperature=0.0)
        plan = tu.extract_json(res.text)
    except Exception as e:  # noqa: BLE001
        log.warning("planner model failed (%s); using rule-based plan", e)
        manager.metrics.record("planner_fallback", error=str(e))
        return rule_based_plan(question, inputs, allow_network)
    return validate_plan(plan, question, inputs, allow_network)
