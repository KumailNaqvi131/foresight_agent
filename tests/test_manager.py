import pytest

from foresight.manager import ModelManager
from foresight.metrics import Metrics
from foresight.scheduler import Scheduler

from conftest import fake_hw


def mgr(cfg, **kw):
    return ModelManager(cfg, Metrics(), fake_hw(), force_backend="stub", **kw)


def test_one_model_resident_lru_eviction(make_cfg):
    m = mgr(make_cfg(max_resident_models=1))
    with m.use("researcher"):
        assert list(m.loaded) == ["researcher"]
    with m.use("coder"):
        assert list(m.loaded) == ["coder"]  # researcher evicted
    ev = m.metrics.of("model_evict")
    assert [e["model"] for e in ev] == ["researcher"]
    assert len(m.metrics.of("model_switch")) == 1


def test_lru_order_with_two_resident(make_cfg):
    m = mgr(make_cfg(max_resident_models=2))
    for name in ["planner", "researcher", "planner", "critic"]:
        with m.use(name):
            pass
    # researcher was least recently used when critic arrived
    assert set(m.loaded) == {"planner", "critic"}
    assert m.metrics.summary()["model_loads"] == 3  # planner reused from cache


def test_memory_budget_forces_eviction(make_cfg):
    # 5 GB budget - 1.5 reserve = 3.5 GB: researcher (~2.4) and critic (~3.4) cannot coexist.
    m = mgr(make_cfg(memory_budget_gb=5.0, max_resident_models=5))
    with m.use("researcher"):
        pass
    with m.use("critic"):
        pass
    assert "researcher" not in m.loaded
    assert m.metrics.of("model_evict")[0]["reason"] == "memory"


def test_pinned_models_are_not_evicted(make_cfg):
    m = mgr(make_cfg(max_resident_models=1))
    held = m.acquire("researcher")
    with pytest.raises(MemoryError):
        m.acquire("coder")
    assert "researcher" in m.loaded
    m.release("researcher")
    m.acquire("coder")
    assert held is not None


def test_infeasible_model_is_never_loaded(make_cfg):
    m = mgr(make_cfg(memory_budget_gb=2.0))  # 0.5 GB usable
    with pytest.raises(MemoryError):
        m.acquire("researcher")
    assert not m.loaded


def test_eager_policy_unloads_on_release(make_cfg):
    m = mgr(make_cfg(max_resident_models=3, eviction_policy="eager"))
    with m.use("planner"):
        assert "planner" in m.loaded
    assert not m.loaded


def test_context_size_selection(make_cfg):
    cfg = make_cfg(memory_budget_gb=8)
    s = Scheduler(cfg, fake_hw(), cfg.model_specs())
    critic = cfg.model_specs()["critic"]  # 384 MB KV per 1k tokens
    assert s.choose_context(critic, 1000, 10, 0).ctx == 2048
    assert s.choose_context(critic, 8000, 10, 0).ctx == 8192
    # tight budget: largest context that still fits
    tight = critic.footprint_gb(4096) + 0.1
    assert s.choose_context(critic, 8000, tight, 0).ctx == 4096


def test_gpu_offload_reduces_ram(make_cfg):
    cfg = make_cfg(use_gpu=True)
    spec = cfg.model_specs()["researcher"]
    cpu = Scheduler(cfg, fake_hw(), cfg.model_specs()).placement(spec, 4096, 0)
    full = Scheduler(cfg, fake_hw(vram=8), cfg.model_specs()).placement(spec, 4096, 8)
    part = Scheduler(cfg, fake_hw(vram=2), cfg.model_specs()).placement(spec, 4096, 2)
    assert cpu.gpu_layers == 0 and full.gpu_layers == 999
    assert 0 < part.gpu_layers < spec.n_layers
    assert full.ram_gb < part.ram_gb < cpu.ram_gb


def test_scheduler_prefers_suitable_and_loaded(make_cfg):
    m = mgr(make_cfg(max_resident_models=2))
    assert m.select("verify").model == "critic"
    assert m.select("code").model == "coder"
    with m.use("researcher"):
        pass
    # researcher already resident: no load cost
    d = m.select("reason")
    assert d.model == "researcher" and d.loaded


def test_result_cache(make_cfg):
    m = mgr(make_cfg())
    msgs = [{"role": "user", "content": "QUESTION:\nwhat?\n\nEVIDENCE:\n[E1] (a) text"}]
    with m.use("researcher") as r:
        a = r.chat(msgs, task="synthesize")
        b = r.chat(msgs, task="synthesize")
    assert a.text == b.text
    assert len(m.metrics.of("generate")) == 1 and len(m.metrics.of("cache_hit")) == 1


def test_fallback_to_stub_when_runtime_missing(make_cfg):
    m = ModelManager(make_cfg(), Metrics(), fake_hw())
    m.cfg.raw["runtime"]["llamacpp"]["server_binary"] = "definitely-not-installed"
    assert m.backend_for(m.specs["planner"]) == "stub"
    assert "planner" in m.fallbacks


# --- plan-aware (Foresight) scheduling ------------------------------------------------
def _run(m, seq):
    for name in seq:
        with m.use(name):
            pass
    return m.metrics.summary()["model_loads"]


def test_plan_policy_beats_lru_on_known_sequence(make_cfg):
    seq = ["planner", "researcher", "critic", "planner"]
    lru = _run(mgr(make_cfg(max_resident_models=2, eviction_policy="lru")), seq)
    m = mgr(make_cfg(max_resident_models=2, eviction_policy="plan"))
    m.set_future(seq)
    plan = _run(m, seq)
    # LRU evicts planner for critic and must reload it; Belady evicts researcher instead.
    assert (lru, plan) == (4, 3)
    assert any(e["reason"] == "not_needed" and e["model"] == "researcher"
               for e in m.metrics.of("model_evict"))


def test_plan_policy_drops_models_not_in_plan(make_cfg):
    m = mgr(make_cfg(max_resident_models=3, eviction_policy="plan"))
    with m.use("planner"):
        pass
    m.set_future(["embedder", "researcher"])
    assert "planner" not in m.loaded  # never needed again -> freed right away
    with m.use("embedder"):
        pass
    for _ in range(3):  # repeated calls to the same model are one plan step
        with m.use("embedder"):
            pass
    assert m.metrics.summary()["model_loads"] == 2


def test_plan_policy_falls_back_to_lru_off_plan(make_cfg):
    m = mgr(make_cfg(max_resident_models=1, eviction_policy="plan"))
    m.set_future(["researcher"])
    for name in ["coder", "researcher", "critic"]:  # coder and critic were not predicted
        with m.use(name):
            pass
    assert list(m.loaded) == ["critic"]


def test_unknown_policy_rejected(make_cfg):
    with pytest.raises(ValueError):
        mgr(make_cfg(eviction_policy="random"))
