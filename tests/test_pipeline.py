import json
import os
import sys
from pathlib import Path

import pytest

from foresight.agent import ResearchAgent
from foresight.orchestrator import planner
from foresight.runtime.stub import StubModel
from foresight.config import ModelSpec


@pytest.fixture
def agent(make_cfg):
    a = ResearchAgent(make_cfg(max_resident_models=1), force_backend="stub")
    yield a
    a.close()


def test_end_to_end_research_folder(agent, sample_project):
    st = agent.research("Compare the methods used in these three research papers and "
                        "identify their major limitations.", [sample_project])
    actions = [s["action"] for s in st.plan["steps"]]
    assert actions[0] == "ingest" and actions[-3:] == ["synthesize", "verify", "report"]
    assert {"analyze_images", "analyze_data", "retrieve"} <= set(actions)
    # per-source retrieval: every paper contributes evidence
    srcs = {e["source_name"] for e in st.evidence}
    assert {"paper1.pdf", "paper2.pdf", "paper3.docx"} <= srcs
    assert "[E" in st.answer
    assert st.verification_summary["total"] > 0 and st.verification_summary["supported"] > 0
    for heading in ("Research Question", "Research Method", "Sources", "Extracted Evidence",
                    "Analysis", "Contradictions", "Verification", "Conclusion"):
        assert f"## {heading}" in st.report_md
    rec = json.loads(Path(st.record_path).read_text())
    assert rec["metrics"]["model_loads"] >= 5
    used = {e["model"] for e in agent.metrics.of("model_load")}
    assert {"planner", "embedder", "vit", "vision", "researcher", "critic"} <= used
    # one model resident at a time on the emulated 8 GB machine
    assert len(agent.manager.loaded) <= 1
    assert st.resources["peak_rss_gb"] > 0


def test_question_without_inputs_offline(agent):
    st = agent.research("Explain why model swapping helps on low memory machines")
    assert [s["action"] for s in st.plan["steps"]] == ["synthesize", "verify", "report"]
    assert st.report_path and Path(st.report_path).exists()


def test_plan_validation_repairs_bad_llm_plan(sample_project):
    inputs = [{"path": str(sample_project / "paper1.pdf"), "kind": "document"},
              {"path": str(sample_project / "diagram.png"), "kind": "image"}]
    bad = {"steps": [{"action": "hack_the_planet"}, {"action": "analyze_images",
                                                     "images": ["diagram.png", "/etc/passwd"]}]}
    plan = planner.validate_plan(bad, "Does the figure support the paper?", inputs, False)
    acts = [s["action"] for s in plan["steps"]]
    assert acts == ["ingest", "retrieve", "analyze_images", "synthesize", "verify", "report"]
    img_step = next(s for s in plan["steps"] if s["action"] == "analyze_images")
    assert img_step["images"] == [str(sample_project / "diagram.png")]
    assert planner.validate_plan("garbage", "q", inputs, False)["planner"] == "rules"


def test_rule_plan_web_and_code():
    p = planner.rule_based_plan("Write a python script for the latest papers on RAG", [], True)
    acts = [s["action"] for s in p["steps"]]
    assert "web_research" in acts and "code" in acts
    assert next(s for s in p["steps"] if s["action"] == "web_research")["source"] == "papers"


def test_stub_critic_verdicts():
    m = StubModel(ModelSpec("critic", "critic", "stub", "x", 1.0), 2048, 0, "stub")
    ev = "EVIDENCE:\n[E1] (p) Quantization reduced model memory by 71 percent."
    sup = json.loads(m.chat([{"role": "user", "content": f"CLAIM:\nQuantization reduced model "
                                                         f"memory by 71 percent.\n\n{ev}"}],
                            task="verify").text)
    con = json.loads(m.chat([{"role": "user", "content": f"CLAIM:\nQuantization did not reduce "
                                                         f"model memory by 71 percent.\n\n{ev}"}],
                            task="verify").text)
    uns = json.loads(m.chat([{"role": "user", "content": f"CLAIM:\nThe moon is made of cheese "
                                                         f"and rock.\n\n{ev}"}],
                            task="verify").text)
    assert (sup["verdict"], con["verdict"], uns["verdict"]) == \
        ("supported", "contradictory", "unsupported")


def test_filesystem_sandbox(agent, tmp_path):
    r = agent.mcp.call("read_file", {"path": "/etc/hostname"})
    assert not r.ok and "PermissionError" in r.error
    r = agent.mcp.call("save_report", {"filename": "../../evil.md", "content": "x"})
    assert r.ok and Path(r.content).parent == agent.tool_ctx.reports_dir
    assert not agent.mcp.call("python", {"code": "print(1)"}).ok  # disabled by default
    assert not agent.mcp.call("search", {"query": "x"}).ok  # network disabled in tests


def test_mcp_server_roundtrip(sample_project, tmp_path):
    """Serve the tools over real MCP stdio and call them through the MCP client bridge."""
    pytest.importorskip("mcp")
    from foresight.mcp.bridge import ExternalMCPServer
    from foresight.mcp.registry import MCPManager
    cfg = tmp_path / "agent.toml"
    cfg.write_text(f'[system]\ndata_dir = "{tmp_path / "d"}"\n[tools]\nallow_network = false\n')
    srv = ExternalMCPServer("ra", sys.executable,
                            ["-m", "foresight", "mcp-serve", "--backend", "stub",
                             "--config", str(cfg), "--root", str(sample_project)],
                            env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])})
    try:
        reg = MCPManager()
        srv.register_into(reg)
        assert "ra.vector_search" in reg.tools and "ra.statistics" in reg.tools
        r = reg.call("ra.statistics", {"path": str(sample_project / "experiment.csv")})
        assert r.ok, r.error
        assert "memory_gb" in json.dumps(r.content)
    finally:
        srv.close()


def test_plan_policy_end_to_end(make_cfg, sample_project):
    q = "Compare the methods used in these three research papers and identify their major limitations."
    loads = {}
    for policy in ("lru", "plan"):
        a = ResearchAgent(make_cfg(max_resident_models=2, eviction_policy=policy,
                                   result_cache=False), force_backend="stub")
        try:
            st = a.research(q, [sample_project], use_planner_model=False)
            loads[policy] = st.metrics.summary()["model_loads"]
            if policy == "plan":
                seq = a.metrics.of("plan_models")[0]["sequence"]
                assert seq[0] == "embedder" and seq[-1] == "critic"
        finally:
            a.close()
    assert loads["plan"] <= loads["lru"]


def test_experiment_runner(make_cfg, sample_project, tmp_path):
    from foresight import experiments
    tasks = experiments.load_tasks(None, None, [str(sample_project)])
    rows = experiments.run(make_cfg(), tasks, ["lru", "plan"], [1], 8.0, 1, tmp_path / "exp",
                           backend="stub", planner_model=False)
    assert [r["error"] for r in rows] == ["", ""]
    summary = (tmp_path / "exp" / "summary.md").read_text()
    assert "| 1 | plan |" in summary and (tmp_path / "exp" / "results.csv").exists()
