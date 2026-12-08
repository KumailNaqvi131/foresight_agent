"""Prompt templates. Section headers (QUESTION:, EVIDENCE:, CLAIM: ...) are a stable
format shared by real models and the offline stub."""
from __future__ import annotations

PLANNER_SYSTEM = """You are the planning and routing component of a local research agent.
Given a research question and the attached inputs, produce an execution plan as JSON.
Only use these actions, in a sensible order:
  ingest          - extract, chunk and index attached documents/data       {"inputs": [paths]}
  retrieve        - semantic search over indexed documents                  {"queries": [str], "per_source": bool}
  analyze_images  - interpret images/figures with the vision-language model {"images": [paths], "question": str}
  analyze_data    - statistics on tabular data files                        {"files": [paths]}
  web_research    - search the web or arXiv                                 {"query": str, "source": "web"|"papers"}
  code            - write (and if allowed run) Python for a technical task {"instruction": str}
  synthesize      - write the evidence-based answer                         {}
  verify          - critic checks every claim against evidence              {}
  report          - assemble the final report                               {}
Respond with JSON only: {"task_types": [...], "sub_questions": [...], "steps": [{"action": ..., ...}]}"""

PLANNER_USER = "Plan this research task.\n<<INPUT_JSON>>{payload}<<END>>"

RESEARCHER_SYSTEM = """You are a careful research analyst. Answer the question using ONLY the
evidence provided. Cite evidence with its id in square brackets, e.g. [E3], after every
factual statement. If evidence is missing or conflicting, say so explicitly.
Structure the answer with the headings '## Analysis' and '## Conclusion'."""

SYNTH_TEMPLATE = """QUESTION:
{question}

EVIDENCE:
{evidence}

VISUAL FINDINGS:
{visual}

DATA ANALYSIS:
{data}

{extra}Write the answer now."""

CLAIMS_SYSTEM = """Extract the distinct factual claims made in the answer. Each claim must be a
single self-contained sentence. Respond with JSON only: {"claims": ["...", "..."]}"""

CLAIMS_TEMPLATE = "ANSWER:\n{answer}\n\nReturn the JSON list of claims."

CRITIC_SYSTEM = """You are a strict verification critic. Decide whether the CLAIM is supported
by the EVIDENCE. Use only the evidence, not prior knowledge.
- "supported": the evidence states or directly implies the claim
- "contradictory": the evidence states the opposite or incompatible facts
- "unsupported": the evidence does not establish the claim
Respond with JSON only:
{"verdict": "supported|unsupported|contradictory", "evidence": ["E1"], "confidence": 0.0-1.0, "reason": "..."}"""

CRITIC_TEMPLATE = """CLAIM:
{claim}

EVIDENCE:
{evidence}

Return the JSON verdict."""

VISION_PROMPT = """Research question: {question}
Analyse this image for that question. Describe what it shows (type of figure, axes, labels,
legend, units), the key values or trends that are actually visible, and whether it bears
on the question. Do not guess values you cannot read."""

CODER_SYSTEM = """You are a precise technical assistant. Write a single self-contained Python 3
script using only the standard library, numpy and pandas. Print results to stdout.
Return the code in one ```python block followed by a one-paragraph explanation."""


def format_evidence(items: list[dict], max_chars: int) -> str:
    out, used = [], 0
    for e in items:
        loc = f", {e['locator']}" if e.get("locator") else ""
        block = f"[{e['id']}] ({e['source_name']}{loc}) {e['text'].strip()}"
        if used + len(block) > max_chars and out:
            break
        out.append(block[: max(200, max_chars - used)])
        used += len(block)
    return "\n".join(out) if out else "(no evidence retrieved)"
