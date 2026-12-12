"""Command-line interface (section 8.1).

    foresight research "Compare these papers" -a ./papers -a graph.png
    foresight shell          # interactive: research / attach / generate_report
    foresight experiment -a ./papers --policies eager,lru,plan --resident 1,2
    foresight hw | models | tools | index | search | bench | mcp-serve
"""
from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
import time
from pathlib import Path

from . import bench
from .config import load_config
from .hardware import detect_hardware


def _cfg(args):
    over: dict = {"system": {}}
    if getattr(args, "budget", None) is not None:
        over["system"]["memory_budget_gb"] = args.budget
    if getattr(args, "max_resident", None) is not None:
        over["system"]["max_resident_models"] = args.max_resident
    if getattr(args, "policy", None):
        over["system"]["eviction_policy"] = args.policy
    if getattr(args, "no_gpu", False):
        over["system"]["use_gpu"] = False
    if getattr(args, "offline", False):
        over["tools"] = {"allow_network": False}
    return load_config(args.config, over)


def _agent(args):
    from .agent import ResearchAgent
    return ResearchAgent(_cfg(args), force_backend=args.backend)


def cmd_hw(args):
    cfg = _cfg(args)
    hw = detect_hardware()
    print(hw.report())
    from .scheduler import Scheduler
    sch = Scheduler(cfg, hw, cfg.model_specs())
    print(f"\nModel memory budget: {sch.total_budget_gb():.2f} GB "
          f"(reserve {sch.reserve} GB{', fixed budget' if cfg.system['memory_budget_gb'] else ''})")
    print(f"{'model':<12}{'size':>7}{'ctx':>7}{'ram':>8}{'vram':>8}{'gpu_layers':>12}  fits")
    for name, spec in cfg.model_specs().items():
        p = sch.choose_context(spec, 4096, sch.total_budget_gb(), hw.vram_free_gb)
        if p:
            print(f"{name:<12}{spec.size_gb:>6.2f}G{p.ctx:>7}{p.ram_gb:>7.2f}G{p.vram_gb:>7.2f}G"
                  f"{p.gpu_layers:>12}  yes")
        else:
            print(f"{name:<12}{spec.size_gb:>6.2f}G{'-':>7}{'-':>8}{'-':>8}{'-':>12}  NO")


def cmd_models(args):
    cfg = _cfg(args)
    from .manager import ModelManager
    mgr = ModelManager(cfg, force_backend=args.backend)
    for name, spec in mgr.specs.items():
        actual = mgr.backend_for(spec)
        present = spec.path(cfg.models_dir).exists() if spec.backend == "llamacpp" else None
        status = "ready" if actual == spec.backend else f"-> {actual}"
        print(f"{name:<11} role={spec.role:<15} backend={spec.backend:<9} {status:<10} "
              f"file={'ok' if present else ('missing' if present is False else '-'):<8} {spec.file}")
        if name in mgr.fallbacks:
            print(f"{'':<11} reason: {mgr.fallbacks[name].splitlines()[0]}")


def cmd_tools(args):
    agent = _agent(args)
    try:
        for server, names in agent.mcp.servers().items():
            print(f"[{server}]")
            for n in names:
                t = agent.mcp.tools[n]
                params = ", ".join(t.input_schema["properties"])
                print(f"  {n}({params}) - {t.description.splitlines()[0] if t.description else ''}")
    finally:
        agent.close()


def _print_result(state):
    vs = state.verification_summary
    print("\n" + "=" * 70)
    print(state.answer)
    print("=" * 70)
    if vs:
        print(f"Verification: {vs['supported']}/{vs['total']} supported, "
              f"{vs['unsupported']} unsupported, {vs['contradictory']} contradictory")
    m = state.metrics.summary()
    print(f"Models loaded {m['model_loads']}x, evicted {m['model_evictions']}x; "
          f"peak RSS {state.resources.get('peak_rss_gb')} GB; wall {m['wall_time_s']} s")
    if state.fallbacks:
        print(f"Stub backend used for: {', '.join(sorted(state.fallbacks))} "
              f"(run `foresight models` for details)")
    print(f"Report: {state.report_path}\nRecord: {state.record_path}")


def cmd_research(args):
    agent = _agent(args)
    try:
        state = agent.research(args.question, args.attach, not args.no_planner_model, args.name)
        _print_result(state)
        if args.metrics:
            agent.metrics.save(Path(args.metrics))
    finally:
        agent.close()


def cmd_index(args):
    agent = _agent(args)
    try:
        docs = agent.kb.add_paths(args.paths)
        print(f"indexed {len(docs)} file(s): {agent.kb.stats()}")
    finally:
        agent.close()


def cmd_search(args):
    agent = _agent(args)
    try:
        r = agent.mcp.call("vector_search", {"query": args.query, "k": args.k})
        for h in r.content if r.ok else []:
            print(f"{h['score']:.3f}  {h['source']} ({h['locator']}): {h['text'][:200]!r}")
        if not r.ok:
            print(r.error)
    finally:
        agent.close()


def cmd_bench(args):
    cfg = _cfg(args)
    results: dict = {"hardware": detect_hardware().to_dict()}
    backends = args.backends.split(",") if args.backends else [args.backend]
    for b in backends:
        rows = bench.bench_models(cfg, args.models.split(",") if args.models else None, b,
                                  args.repeats, args.max_tokens)
        results[f"models[{b or 'configured'}]"] = rows
        print(f"\n== model benchmark ({b or 'configured backends'}) ==\n{bench.table(rows)}")
    seq = (args.sequence or "planner,embedder,researcher,embedder,critic,researcher,critic").split(",")
    sw = []
    for mr in (1, 2, 3):
        for pol in ("eager", "lru", "plan"):
            sw.append(bench.bench_switching(cfg, seq, args.backend, mr, pol))
    results["switching"] = sw
    print(f"\n== model switching: {' -> '.join(seq)} ==\n{bench.table(sw)}")
    out = bench.save(results, Path(args.out))
    print(f"\nsaved {out}")


def cmd_experiment(args):
    from . import experiments
    base = _cfg(args)
    tasks = experiments.load_tasks(args.questions, args.question, args.attach)
    out = Path(args.out or f".agent_data/experiments/{time.strftime('%Y%m%d-%H%M%S')}")
    experiments.run(base, tasks, args.policies.split(","),
                    [int(x) for x in args.resident.split(",")], args.budget, args.repeats, out,
                    args.backend, not args.no_planner_model)
    print("\n" + (out / "summary.md").read_text())
    print(f"results: {out / 'results.csv'}")


def cmd_mcp_serve(args):
    from .mcp.bridge import serve
    agent = _agent(args)
    for r in args.root:
        agent.tool_ctx.add_root(Path(r).expanduser())
    try:
        serve(agent.mcp, args.transport)
    finally:
        agent.close()


SHELL_HELP = """commands:
  research "<question>"   set the research question
  attach <path>           attach a file or folder (repeatable)
  detach                  clear attachments
  generate_report         run the research pipeline and write the report
  ask "<question>"        research immediately with current attachments
  search "<query>"        semantic search in the knowledge base
  tool <name> {json}      call an MCP tool directly
  tools                   list MCP tools
  status                  memory + loaded models
  help / quit"""


def cmd_shell(args):
    agent = _agent(args)
    question, attachments = None, []
    print("Research agent shell. Type 'help' for commands.")
    try:
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            try:
                parts = shlex.split(line)
            except ValueError as e:
                print(f"parse error: {e}")
                continue
            cmd, rest = parts[0], parts[1:]
            try:
                if cmd in ("quit", "exit"):
                    break
                elif cmd == "help":
                    print(SHELL_HELP)
                elif cmd == "research":
                    question = " ".join(rest)
                    print(f"question set; attach inputs, then generate_report")
                elif cmd == "attach":
                    for p in rest:
                        if not Path(p).expanduser().exists():
                            print(f"not found: {p}")
                        else:
                            attachments.append(str(Path(p).expanduser()))
                            print(f"attached {p}")
                elif cmd == "detach":
                    attachments = []
                elif cmd in ("generate_report", "ask"):
                    if cmd == "ask":
                        question = " ".join(rest)
                    if not question:
                        print('set a question first: research "..."')
                        continue
                    _print_result(agent.research(question, attachments))
                elif cmd == "search":
                    r = agent.mcp.call("vector_search", {"query": " ".join(rest), "k": 5})
                    print(r.text())
                elif cmd == "tool":
                    targs = json.loads(" ".join(rest[1:])) if len(rest) > 1 else {}
                    print(agent.mcp.call(rest[0], targs).text())
                elif cmd == "tools":
                    for s, names in agent.mcp.servers().items():
                        print(f"[{s}] {', '.join(names)}")
                elif cmd == "status":
                    print(json.dumps(agent.manager.status(), indent=2))
                else:
                    print(f"unknown command '{cmd}'. Type 'help'.")
            except Exception as e:  # noqa: BLE001
                print(f"error: {type(e).__name__}: {e}")
    finally:
        agent.close()


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="TOML config (default: ./agent.toml if present)")
    common.add_argument("--backend", help="force one backend for all models (e.g. stub, llamacpp)")
    common.add_argument("--budget", type=float, help="model memory budget in GB (emulate e.g. 8)")
    common.add_argument("--max-resident", type=int, help="max models resident at once")
    common.add_argument("--policy", choices=["lru", "eager", "plan"],
                        help="eviction policy (plan = plan-aware Foresight scheduling)")
    common.add_argument("--no-gpu", action="store_true", help="disable GPU offloading")
    common.add_argument("--offline", action="store_true", help="disable network tools")
    common.add_argument("-v", "--verbose", action="store_true")

    p = argparse.ArgumentParser(prog="foresight", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hw", parents=[common], help="hardware report and model fit").set_defaults(fn=cmd_hw)
    sub.add_parser("models", parents=[common], help="model files / backend status").set_defaults(fn=cmd_models)
    sub.add_parser("tools", parents=[common], help="list MCP tools").set_defaults(fn=cmd_tools)
    sub.add_parser("shell", parents=[common], help="interactive shell").set_defaults(fn=cmd_shell)

    r = sub.add_parser("research", parents=[common], help="run a research task")
    r.add_argument("question")
    r.add_argument("-a", "--attach", action="append", default=[], help="file or folder")
    r.add_argument("--name", help="report file name (without extension)")
    r.add_argument("--no-planner-model", action="store_true", help="use rule-based planning")
    r.add_argument("--metrics", help="write the full event log JSON here")
    r.set_defaults(fn=cmd_research)

    i = sub.add_parser("index", parents=[common], help="ingest files into the knowledge base")
    i.add_argument("paths", nargs="+")
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", parents=[common], help="semantic search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(fn=cmd_search)

    b = sub.add_parser("bench", parents=[common], help="benchmark models, backends and switching")
    b.add_argument("--models", help="comma-separated model names (default: all)")
    b.add_argument("--backends", help="compare backends, e.g. llamacpp,vllm")
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--max-tokens", type=int, default=128)
    b.add_argument("--sequence", help="model sequence for the switching benchmark")
    b.add_argument("--out", default=".agent_data/bench/results.json")
    b.set_defaults(fn=cmd_bench)

    e = sub.add_parser("experiment", parents=[common],
                       help="compare scheduling policies on research tasks")
    e.add_argument("question", nargs="?", help="research question (default: sample question)")
    e.add_argument("-a", "--attach", action="append", default=[], help="file or folder")
    e.add_argument("--questions", help="JSONL file of tasks: {id, question, attachments}")
    e.add_argument("--policies", default="eager,lru,plan")
    e.add_argument("--resident", default="1,2", help="max resident models to test, e.g. 1,2,3")
    e.add_argument("--repeats", type=int, default=1)
    e.add_argument("--no-planner-model", action="store_true",
                   help="rule-based plans (same plan for every run)")
    e.add_argument("--out", help="output folder (default: .agent_data/experiments/<time>)")
    e.set_defaults(fn=cmd_experiment)

    m = sub.add_parser("mcp-serve", parents=[common], help="expose the tools as an MCP server")
    m.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    m.add_argument("--root", action="append", default=[],
                   help="extra directory the file tools may access (repeatable)")
    m.set_defaults(fn=cmd_mcp_serve)
    return p


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    args.fn(args)


if __name__ == "__main__":
    main()
