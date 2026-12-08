import psutil

from foresight.manager import ModelManager
from foresight.metrics import Metrics

from conftest import fake_hw


def test_llamacpp_backend_lifecycle(make_cfg, fake_llama_bin, tmp_path):
    cfg = make_cfg(max_resident_models=1, result_cache=False)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    for spec in cfg.model_specs().values():
        if spec.backend == "llamacpp":
            spec.path(cfg.models_dir).write_bytes(b"GGUF")
            if spec.mmproj:
                spec.mmproj_path(cfg.models_dir).write_bytes(b"GGUF")
    m = ModelManager(cfg, Metrics(), fake_hw())
    assert m.backend_for(m.specs["researcher"]) == "llamacpp"

    with m.use("researcher") as r:
        pid = r.pid()
        assert psutil.pid_exists(pid)
        res = r.chat([{"role": "user", "content": "hi"}])
        assert "qwen2.5-3b" in res.text and res.completion_tokens == 5
    with m.use("embedder") as e:  # evicts researcher -> its server process must exit
        v = e.embed(["abc", "abcdef"])
        assert v.shape == (2, 3)
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE

    img = tmp_path / "x.png"
    from PIL import Image
    Image.new("RGB", (8, 8), "red").save(img)
    with m.use("vision") as vlm:
        out = vlm.chat([{"role": "user", "content": "describe"}], images=[str(img)])
        assert '"images": 1' in out.text and "mmproj" in out.text
    m.shutdown()
    assert m.metrics.summary()["model_loads"] == 3
