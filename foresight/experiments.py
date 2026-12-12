"""Experiment runner: the same research tasks under different scheduling configurations.

    foresight experiment -a examples/sample_project --policies eager,lru,plan --resident 1,2

Every run gets a fresh data directory (no shared index, no result cache), so each
configuration pays the full cost of embedding, loading and generation. Results go to
<out>/results.csv, results.jsonl and summary.md.
"""
from __future__ import annotations

import csv
import itertools
import json
import logging
import statistics
import time
from pathlib import Path

from .config import Config, _deep_merge

log = logging.getLogger(__name__)

DEFAULT_QUESTION = ("Compare the methods used in these three research papers and identify "
                    "their major limitations.")

METRICS = ["wall_time_s", "model_loads", "model_evictions", "model_switches", "total_load_s",
           "total_generate_s", "peak_rss_gb", "support_rate"]


def load_tasks(questions_file: str | None, question: str | None,
               attachments: list[str]) -> list[dict]:
    """Tasks from a JSONL file ({"id", "question", "attachments"}) or a single question."""
    if questions_file:
        tasks = []
        for i, line in enumerate(Path(questions_file).read_text().splitlines()):
            if line.strip():
                t = json.loads(line)
                tasks.append({"id": t.get("id", f"q{i + 1}"), "question": t["question"],
                              "attachments": t.get("attachments", [])})
        return tasks
    return [{"id": "q1", "question": question or DEFAULT_QUESTION, "attachments": attachments}]


def run_one(base: Config, task: dict, policy: str, resident: int, budget: float | None,
            run_dir: Path, backend: str | None, planner_model: bool) -> dict:
    from .agent import ResearchAgent
    system = {"eviction_policy": policy, "max_resident_models": resident,
              "result_cache": False, "data_dir": str(run_dir)}
    if budget is not None:
        system["memory_budget_gb"] = budget
    cfg = Config(_deep_merge(base.raw, {"system": system}), base.base_dir)
    row = {"task": task["id"], "policy": policy, "max_resident": resident,
           "budget_gb": budget, "backend": backend or "configured"}
    agent = ResearchAgent(cfg, force_backend=backend)
    try:
        st = agent.research(task["question"], task["attachments"], planner_model, "report")
        m = st.metrics.summary()
        vs = st.verification_summary or {}
        row.update({k: m[k] for k in METRICS if k in m})
        row.update(peak_rss_gb=st.resources.get("peak_rss_gb"),
                   peak_model_gb=round(agent.manager.peak_resident_gb, 2),
                   support_rate=vs.get("support_rate"), claims=vs.get("total"),
                   refined=st.refined, plan=" > ".join(s["action"] for s in st.plan["steps"]),
                   load_sequence=" > ".join(e["model"] for e in agent.metrics.of("model_load")),
                   stub_models=",".join(sorted(st.fallbacks)), report=st.report_path, error="")
    except Exception as e:  # noqa: BLE001
        log.exception("run failed")
        row["error"] = f"{type(e).__name__}: {e}"
    finally:
        agent.close()
    return row


def run(base: Config, tasks: list[dict], policies: list[str], residents: list[int],
        budget: float | None, repeats: int, out: Path, backend: str | None = None,
        planner_model: bool = True) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    combos = list(itertools.product(tasks, residents, policies, range(repeats)))
    for n, (task, resident, policy, rep) in enumerate(combos, 1):
        name = f"{task['id']}_{policy}_r{resident}_{rep}"
        print(f"[{n}/{len(combos)}] {name} ...", flush=True)
        t = time.perf_counter()
        row = run_one(base, task, policy, resident, budget, out / "runs" / name, backend,
                      planner_model)
        row["repeat"] = rep
        rows.append(row)
        status = row["error"] or (f"loads={row.get('model_loads')} "
                                  f"load_s={row.get('total_load_s')} "
                                  f"peak_rss={row.get('peak_rss_gb')} GB")
        print(f"    {time.perf_counter() - t:.1f}s  {status}", flush=True)
        _save(rows, out)  # keep partial results if a later run crashes
    (out / "summary.md").write_text(summarize(rows))
    return rows


def _save(rows: list[dict], out: Path):
    with open(out / "results.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return statistics.mean(vals)


def _sd(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def summarize(rows: list[dict]) -> str:
    """Markdown table: mean (± sd) per (max_resident, policy), plus change vs. LRU."""
    ok = [r for r in rows if not r.get("error")]
    groups: dict[tuple, list[dict]] = {}
    for r in ok:
        groups.setdefault((r["max_resident"], r["policy"]), []).append(r)
    cols = ["model_loads", "total_load_s", "wall_time_s", "peak_model_gb", "peak_rss_gb",
            "support_rate"]
    lines = ["# Scheduling experiment", "",
             f"{len(ok)} successful run(s), {len(rows) - len(ok)} failed. Mean ± sd over "
             "tasks and repeats. Δ is the change relative to LRU at the same residency limit.",
             "", "| max resident | policy | runs | " + " | ".join(cols) + " | Δ loads vs LRU | "
             "Δ load time vs LRU |",
             "|---|---|---|" + "---|" * len(cols) + "---|---|"]
    for (resident, policy), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        cells = []
        for c in cols:
            m = _mean([r.get(c) for r in rs])
            cells.append("-" if m is None else f"{m:.2f} ± {_sd([r.get(c) for r in rs]):.2f}")
        lru = groups.get((resident, "lru"))
        d_loads = d_time = "-"
        if lru and policy != "lru":
            for key, target in (("model_loads", "loads"), ("total_load_s", "time")):
                a, b = _mean([r.get(key) for r in rs]), _mean([r.get(key) for r in lru])
                if a is not None and b:
                    val = f"{100 * (a - b) / b:+.0f}%"
                    if target == "loads":
                        d_loads = val
                    else:
                        d_time = val
        lines.append(f"| {resident} | {policy} | {len(rs)} | " + " | ".join(cells)
                     + f" | {d_loads} | {d_time} |")
    failed = [r for r in rows if r.get("error")]
    if failed:
        lines += ["", "## Failed runs", ""]
        lines += [f"- {r['task']} {r['policy']} r{r['max_resident']}: {r['error']}"
                  for r in failed]
    return "\n".join(lines) + "\n"
