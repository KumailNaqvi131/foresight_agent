"""Final report assembly (section 6): markdown report + JSON research record."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

from .. import textutil as tu


def split_answer(answer: str) -> tuple[str, str]:
    """Split an answer into (analysis, conclusion) using '## Conclusion' if present."""
    m = re.search(r"^#+\s*Conclusions?\s*$", answer, re.M | re.I)
    if m:
        analysis = re.sub(r"^#+\s*Analysis\s*$", "", answer[: m.start()], flags=re.M | re.I)
        return analysis.strip(), answer[m.end():].strip()
    return re.sub(r"^#+\s*Analysis\s*$", "", answer, flags=re.M | re.I).strip(), ""


def build_markdown(state) -> str:
    vs = state.verification_summary
    analysis, conclusion = split_answer(state.answer)
    if not conclusion:
        first = tu.sentences(re.sub(r"\[E\d+\]", "", analysis))[:2]
        conclusion = " ".join(first) or "No conclusion could be drawn from the available evidence."
    if vs and vs["total"]:
        conclusion += (f"\n\n*Verification: {vs['supported']}/{vs['total']} claims supported by the "
                       f"evidence, {vs['unsupported']} unsupported, {vs['contradictory']} "
                       f"contradictory.*")

    L = [f"# Research Report", "",
         f"*Generated {dt.datetime.now():%Y-%m-%d %H:%M} by Foresight (resource-aware research agent).*", "",
         "## Research Question", "", state.question, ""]

    L += ["## Research Method", "",
          f"Planner: {state.plan.get('planner', '?')}. Task types: "
          f"{', '.join(state.plan.get('task_types', []))}.", ""]
    for i, s in enumerate(state.plan["steps"], 1):
        details = {k: v for k, v in s.items() if k != "action"}
        d = ", ".join(f"{k}={_short(v)}" for k, v in details.items())
        L.append(f"{i}. **{s['action']}**" + (f" — {d}" if d else ""))
    models_used = sorted({e["model"] for e in state.metrics.of("model_load")})
    L += ["", f"Models used: {', '.join(models_used) or 'none'}.", ""]

    L += ["## Sources", ""]
    if state.sources:
        L += ["| # | Source | Type | Details |", "|---|---|---|---|"]
        for i, s in enumerate(state.sources, 1):
            L.append(f"| {i} | {s['name']} | {s['kind']} | {s.get('detail', '')} |")
    else:
        L.append("No sources were available.")
    L.append("")

    L += ["## Extracted Evidence", ""]
    if state.evidence:
        L += ["| ID | Source | Location | Excerpt |", "|---|---|---|---|"]
        for e in state.evidence:
            excerpt = tu.truncate(re.sub(r"\s+", " ", e["text"]), 220).replace("|", "\\|")
            L.append(f"| {e['id']} | {e['source_name']} | {e.get('locator', '')} | {excerpt} |")
    else:
        L.append("No evidence was retrieved.")
    L.append("")

    if state.visual_findings:
        L += ["### Image Findings", ""]
        for f in state.visual_findings:
            L += [f"**{Path(f['path']).name}** — {f['interpretation']}", ""]
    if state.data_findings:
        L += ["### Data Analysis", ""]
        for f in state.data_findings:
            L += ["```", f["summary"], "```", ""]
            if f.get("plot"):
                L += [f"![plot]({f['plot']})", ""]
    if state.code_output:
        L += ["### Technical / Code Output", "", state.code_output, ""]

    L += ["## Analysis", "", analysis or "(no analysis produced)", ""]

    contra = [v for v in state.verifications if v["verdict"] == "contradictory"]
    L += ["## Contradictions", ""]
    if contra:
        for v in contra:
            L.append(f"- **{v['claim']}** — {v['reason']} (evidence: {', '.join(v['evidence']) or '—'})")
    else:
        L.append("No contradictions between claims and evidence were detected.")
    L.append("")

    L += ["## Verification", ""]
    if state.verifications:
        L += ["| Claim | Verdict | Evidence | Reason |", "|---|---|---|---|"]
        icon = {"supported": "✅ supported", "unsupported": "⚠️ unsupported",
                "contradictory": "❌ contradictory"}
        for v in state.verifications:
            L.append(f"| {tu.truncate(v['claim'], 160).replace('|', '/')} | {icon[v['verdict']]} | "
                     f"{', '.join(v['evidence']) or '—'} | {tu.truncate(v['reason'], 160).replace('|', '/')} |")
        if state.refined:
            L += ["", "*The critic flagged unsupported claims; additional evidence was retrieved "
                      "and the answer was revised once before this verification.*"]
    else:
        L.append("Verification was not run.")
    L.append("")

    L += ["## Conclusion", "", conclusion, ""]

    m = state.metrics.summary()
    res = state.resources
    L += ["## Appendix: Resource Usage", "",
          f"- Wall time: {m['wall_time_s']} s (model loading {m['total_load_s']} s, "
          f"generation {m['total_generate_s']} s)",
          f"- Model loads: {m['model_loads']}, evictions: {m['model_evictions']}, "
          f"switches: {m['model_switches']}",
          f"- Peak process-tree RSS: {res.get('peak_rss_gb')} GB"
          + (f", peak GPU memory: {res.get('peak_gpu_used_gb')} GB" if res.get('peak_gpu_used_gb') is not None else ""),
          f"- Tool calls: {m['tool_calls']} ({', '.join(m['tools_used'])}), errors: {m['tool_errors']}",
          ""]
    L += ["| Model | Loads | Load s | Calls | Gen s | Tokens/s |", "|---|---|---|---|---|---|"]
    for name, pm in m["per_model"].items():
        L.append(f"| {name} | {pm['loads']} | {pm['load_s']} | {pm['calls']} | {pm['gen_s']} | "
                 f"{pm['tokens_per_s'] or '—'} |")
    if state.fallbacks:
        L += ["", "Models running on the offline stub backend (weights or runtime missing): "
              + ", ".join(sorted(state.fallbacks)) + "."]
    return "\n".join(L) + "\n"


def _short(v) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(Path(str(x)).name if "/" in str(x) else str(x) for x in v[:4]) + \
            (", …" if len(v) > 4 else "") + "]"
    s = str(v)
    return tu.truncate(Path(s).name if "/" in s and len(s) < 300 else s, 80)


def build_record(state) -> dict:
    return {
        "question": state.question,
        "inputs": state.inputs,
        "plan": state.plan,
        "sources": state.sources,
        "evidence": state.evidence,
        "visual_findings": state.visual_findings,
        "data_findings": state.data_findings,
        "web_findings": state.web_findings,
        "code_output": state.code_output,
        "answer": state.answer,
        "verifications": state.verifications,
        "verification_summary": state.verification_summary,
        "refined": state.refined,
        "metrics": state.metrics.summary(),
        "resources": state.resources,
        "fallbacks": state.fallbacks,
    }
