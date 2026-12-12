"""Research Orchestrator (section 9): plan -> execute steps -> synthesize -> verify -> report.

All external capabilities go through MCP tools; all model use goes through the
Model Manager, which decides what is resident.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import textutil as tu
from ..ingest import classify, discover
from ..metrics import Metrics
from ..mcp.servers import format_statistics
from . import planner, prompts, report, verifier

log = logging.getLogger(__name__)


@dataclass
class ResearchState:
    question: str
    inputs: list[dict]
    metrics: Metrics
    plan: dict = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    visual_findings: list[dict] = field(default_factory=list)
    data_findings: list[dict] = field(default_factory=list)
    web_findings: list[dict] = field(default_factory=list)
    code_output: str = ""
    answer: str = ""
    verifications: list[dict] = field(default_factory=list)
    verification_summary: dict = field(default_factory=dict)
    refined: bool = False
    resources: dict = field(default_factory=dict)
    fallbacks: dict = field(default_factory=dict)
    report_md: str = ""
    report_path: str | None = None
    record_path: str | None = None

    def add_evidence(self, source: str, text: str, locator: str = "", kind: str = "text",
                     score: float | None = None) -> str:
        key = (source, text[:150])
        for e in self.evidence:
            if (e["source"], e["text"][:150]) == key:
                return e["id"]
        eid = f"E{len(self.evidence) + 1}"
        self.evidence.append({"id": eid, "source": source,
                              "source_name": Path(source).name if "/" in source else source,
                              "locator": locator, "text": text, "kind": kind,
                              "score": None if score is None else round(score, 4)})
        return eid


class Orchestrator:
    def __init__(self, agent):
        self.agent = agent
        self.manager = agent.manager
        self.mcp = agent.mcp
        self.cfg = agent.cfg
        tools = self.cfg.raw.get("tools", {})
        self.allow_network = bool(tools.get("allow_network", True))
        self.max_refine = int(self.cfg.raw.get("verification", {}).get("refine_rounds", 1))
        self.unsupported_threshold = float(
            self.cfg.raw.get("verification", {}).get("refine_if_unsupported_over", 0.4))

    # ------------------------------------------------------------------------
    def run(self, question: str, attachments: list[str] | None = None,
            use_planner_model: bool = True, report_name: str | None = None) -> ResearchState:
        files = discover(attachments or [])
        for f in files:
            self.agent.tool_ctx.add_root(f)
        inputs = [{"path": str(f), "kind": classify(f)} for f in files]
        state = ResearchState(question, inputs, self.manager.metrics)
        mon = self.agent.monitor
        try:
            with self.manager.metrics.timer("stage", stage="plan"):
                state.plan = planner.make_plan(self.manager, question, inputs,
                                               self.allow_network, use_planner_model)
            log.info("plan: %s", [s["action"] for s in state.plan["steps"]])
            # Foresight: the plan tells the Model Manager which models come next.
            self.manager.set_future(self.expected_models(state.plan))
            for step in state.plan["steps"]:
                action = step["action"]
                with self.manager.metrics.timer("stage", stage=action):
                    getattr(self, f"_do_{action}")(state, step)
        finally:
            self.manager.clear_future()
            mon.sample()
            state.resources = mon.summary()
            state.fallbacks = dict(self.manager.fallbacks)
        return self._finish(state, report_name)

    # --- plan -> model sequence ---------------------------------------------------
    def _predict(self, task: str) -> str | None:
        """The model the scheduler would pick for a task type (ignoring what is loaded)."""
        try:
            return self.manager.scheduler.select(task, set()).model
        except (MemoryError, ValueError):
            return None

    def expected_models(self, plan: dict) -> list[str]:
        """The order in which the plan's steps will use models (mirrors the _do_* methods)."""
        emb, vit = self.agent.kb.embed_model, self.agent.kb.image_model
        seq: list[str | None] = []
        for step in plan["steps"]:
            a = step["action"]
            if a in ("ingest", "retrieve", "web_research"):
                seq.append(emb)
            elif a == "analyze_images":
                seq += [vit, self._predict("vision")]
                if len(step.get("images", [])) > 1:
                    seq.append(vit)  # image similarity search
            elif a == "code":
                seq.append(self._predict("code"))
            elif a == "synthesize":
                seq.append(self._predict("synthesize"))
            elif a == "verify":
                critic = self._predict("verify")
                seq += [critic, emb, critic]  # claims -> evidence retrieval -> judging
        return [m for m in seq if m]

    # --- steps -----------------------------------------------------------------
    def _do_ingest(self, state, step):
        for p in step["inputs"]:
            r = self.mcp.call("add_document", {"path": p})
            kind = classify(Path(p))
            doc = next((d for d in self.agent.kb.documents.values() if d.path == p), None)
            detail = ""
            if doc is not None:
                detail = (f"{doc.meta.get('rows')} rows, columns: {', '.join(doc.meta.get('columns', [])[:8])}"
                          if kind == "data" else f"{doc.meta.get('pages', 1)} page(s), "
                                                 f"{doc.meta.get('chars', 0):,} chars")
            if not r.ok:
                detail = f"extraction failed: {r.error}"
            state.sources.append({"name": Path(p).name, "path": p, "kind": kind, "detail": detail})

    def _do_retrieve(self, state, step):
        k = int(self.cfg.retrieval["top_k"])
        doc_sources = [s["path"] for s in state.sources if s["kind"] == "document"]
        targets = doc_sources if step.get("per_source") and len(doc_sources) > 1 else [""]
        per = max(2, k // len(targets)) if len(targets) > 1 else k
        for q in step["queries"]:
            for src in targets:
                r = self.mcp.call("vector_search", {"query": q, "k": per, "source": src})
                if not r.ok:
                    continue
                for h in r.content:
                    path = next((s["path"] for s in state.sources if s["name"] == h["source"]),
                                h["source"])
                    state.add_evidence(path, h["text"], h["locator"], "text", h["score"])

    def _do_analyze_images(self, state, step):
        q = prompts.VISION_PROMPT.format(question=step.get("question", state.question))
        # Image -> ViT: embed every image first (one encoder session) for similarity search.
        for p in step["images"]:
            self.mcp.call("add_document", {"path": p})
        # Image -> VLM: interpretation of each image.
        for p in step["images"]:
            state.sources.append({"name": Path(p).name, "path": p, "kind": "image", "detail": ""})
            r = self.mcp.call("analyze_image", {"path": p, "question": q})
            text = r.content["interpretation"] if r.ok else f"(analysis failed: {r.error})"
            if r.ok:
                f = r.content["features"]
                state.sources[-1]["detail"] = f"{f['width']}x{f['height']}, {f['likely_content']}"
            eid = state.add_evidence(p, f"Image analysis: {text}", "image", "visual")
            state.visual_findings.append({"path": p, "evidence_id": eid, "interpretation": text})
        sims = self.mcp.call("image_similarity", {"path": step["images"][0], "k": 3}) \
            if len(step["images"]) > 1 else None
        if sims and sims.ok and sims.content:
            state.visual_findings[0]["similar_images"] = sims.content

    def _do_analyze_data(self, state, step):
        allow_plot = self.cfg.raw.get("tools", {}).get("allow_plotting", True)
        for p in step["files"]:
            r = self.mcp.call("statistics", {"path": p})
            if not r.ok:
                state.data_findings.append({"path": p, "summary": f"statistics failed: {r.error}"})
                continue
            summary = format_statistics(Path(p).name, r.content)
            eid = state.add_evidence(p, f"Statistical analysis: {summary}", "statistics", "data")
            finding = {"path": p, "evidence_id": eid, "summary": summary, "stats": r.content}
            if allow_plot and r.content["numeric"]:
                pr = self.mcp.call("plotting", {"path": p})
                if pr.ok:
                    finding["plot"] = pr.content
            state.data_findings.append(finding)

    def _do_web_research(self, state, step):
        tool = "search_papers" if step.get("source") == "papers" else "search"
        r = self.mcp.call(tool, {"query": step.get("query", state.question), "max_results": 5})
        if not r.ok:
            state.web_findings.append({"error": r.error})
            return
        for item in r.content:
            url = item.get("url", "")
            text = item.get("summary") or item.get("snippet") or ""
            title = item.get("title", url)
            state.web_findings.append(item)
            state.sources.append({"name": tu.truncate(title, 80), "path": url, "kind": "web",
                                  "detail": url})
            if text:
                # Index into the knowledge base too, so the critic can retrieve it later.
                self.agent.kb.add_text(f"{title}. {text}", url)
                state.add_evidence(url, f"{title}. {text}", item.get("year", ""), "web")

    def _do_code(self, state, step):
        allow_exec = self.cfg.raw.get("tools", {}).get("allow_code_execution", False)
        ctx = "\n".join(f"- {s['name']} ({s['kind']}): {s['path']}" for s in state.sources)
        with self.manager.for_task("code") as coder:
            res = coder.chat([{"role": "system", "content": prompts.CODER_SYSTEM},
                              {"role": "user", "content": f"TASK:\n{step.get('instruction', state.question)}"
                                                          f"\n\nAVAILABLE FILES:\n{ctx}"}],
                             task="code", max_tokens=900)
        out = res.text
        m = re.search(r"```python\s*(.*?)```", res.text, re.S)
        if allow_exec and m:
            r = self.mcp.call("python", {"code": m.group(1)})
            out += "\n\n**Execution output:**\n```\n" + (r.text(3000) if r.ok else r.error) + "\n```"
            if r.ok and r.content.get("stdout"):
                state.add_evidence("code execution", r.content["stdout"][:2000], "stdout", "compute")
        state.code_output = out

    def _synth_prompt(self, state, max_ev_chars: int, extra: str = "") -> str:
        visual = "\n".join(f"[{f['evidence_id']}] {Path(f['path']).name}: {f['interpretation']}"
                           for f in state.visual_findings) or "(none)"
        data = "\n".join(f"[{f.get('evidence_id', '?')}] {f['summary']}"
                         for f in state.data_findings) or "(none)"
        text_ev = [e for e in state.evidence if e["kind"] not in ("visual", "data")]
        return prompts.SYNTH_TEMPLATE.format(
            question=state.question, evidence=prompts.format_evidence(text_ev, max_ev_chars),
            visual=visual, data=data, extra=extra)

    def _do_synthesize(self, state, step, extra: str = ""):
        max_tokens = 900
        est = len(self._synth_prompt(state, 10**9, extra)) // 3 + max_tokens + 200
        with self.manager.for_task("synthesize", needed_tokens=est) as model:
            # Fit evidence into the context the scheduler could afford.
            budget_chars = max(1500, (model.ctx - max_tokens - 400) * 3)
            prompt = self._synth_prompt(state, budget_chars, extra)
            res = model.chat([{"role": "system", "content": prompts.RESEARCHER_SYSTEM},
                              {"role": "user", "content": prompt}],
                             task="synthesize", max_tokens=max_tokens, temperature=0.2)
        state.answer = res.text.strip()

    def _do_verify(self, state, step):
        for round_ in range(self.max_refine + 1):
            claims = verifier.extract_claims(self.manager, state.answer)
            evidence_for = self._claim_evidence(state, claims)
            state.verifications = verifier.judge(self.manager, claims, evidence_for)
            state.verification_summary = verifier.summarize(state.verifications)
            vs = state.verification_summary
            bad = [v for v in state.verifications if v["verdict"] != "supported"]
            if (round_ >= self.max_refine or not vs["total"]
                    or (vs["unsupported"] + vs["contradictory"]) / vs["total"] <= self.unsupported_threshold):
                break
            # Critic requests additional evidence: retrieve for weak claims, then re-synthesize.
            before = len(state.evidence)
            for v in bad:
                r = self.mcp.call("vector_search", {"query": v["claim"], "k": 3})
                for h in (r.content if r.ok else []):
                    path = next((s["path"] for s in state.sources if s["name"] == h["source"]),
                                h["source"])
                    state.add_evidence(path, h["text"], h["locator"], "text", h["score"])
            if len(state.evidence) == before:
                break
            notes = "\n".join(f"- {v['claim']} -> {v['verdict']}: {v['reason']}" for v in bad)
            state.refined = True
            self.manager.metrics.record("refine", round=round_ + 1, flagged=len(bad))
            self._do_synthesize(state, step, extra=f"CRITIC NOTES:\nThese claims from a previous "
                                                  f"draft were not supported; fix or remove them:\n"
                                                  f"{notes}\n\n")

    def _claim_evidence(self, state, claims: list[str]) -> dict[int, list[dict]]:
        """Cited evidence + freshly retrieved chunks for each claim (one embedder session)."""
        out: dict[int, list[dict]] = {}
        by_id = {e["id"]: e for e in state.evidence}
        nonretrieved = [e for e in state.evidence if e["kind"] in ("visual", "data", "web", "compute")]
        has_index = len(self.agent.kb.text_index) > 0
        lines = [l for l in state.answer.splitlines() if l.strip()]
        for i, claim in enumerate(claims):
            # Evidence the answer itself cited next to this claim.
            best = max(lines, key=lambda l: tu.overlap(claim, l), default="")
            items = [by_id[c] for c in re.findall(r"\[(E\d+)\]", best) if c in by_id]
            if has_index:
                r = self.mcp.call("vector_search", {"query": claim, "k": 4})
                for h in (r.content if r.ok else []):
                    path = next((s["path"] for s in state.sources if s["name"] == h["source"]),
                                h["source"])
                    eid = state.add_evidence(path, h["text"], h["locator"], "text", h["score"])
                    items.append(by_id.get(eid) or next(e for e in state.evidence if e["id"] == eid))
            items += [e for e in nonretrieved if e not in items]
            out[i] = items[:8]
        return out

    def _do_report(self, state, step):
        pass  # assembled in _finish, once resource measurements are final

    # --- output ------------------------------------------------------------------
    def _finish(self, state, report_name):
        state.resources = self.agent.monitor.summary()
        state.report_md = report.build_markdown(state)
        stem = report_name or _slug(state.question)
        r = self.mcp.call("save_report", {"filename": f"{stem}.md", "content": state.report_md})
        state.report_path = r.content if r.ok else None
        rec = self.mcp.call("save_report", {"filename": f"{stem}.json", "content":
                            json.dumps(report.build_record(state), indent=2, default=str)})
        state.record_path = rec.content if rec.ok else None
        return state


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]
    return s or "report"
