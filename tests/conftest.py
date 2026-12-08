import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from foresight.config import load_config  # noqa: E402
from foresight.hardware import GPUInfo, HardwareInfo  # noqa: E402


def fake_hw(ram_avail=8.0, vram=0.0):
    gpus = [GPUInfo("FakeGPU", vram, vram)] if vram else []
    return HardwareInfo(ram_total_gb=16, ram_available_gb=ram_avail, cpu="cpu", cpu_cores=4,
                        gpus=gpus, storage_free_gb=100)


@pytest.fixture
def make_cfg(tmp_path):
    def _make(**system):
        sysd = {"memory_budget_gb": 8, "reserve_gb": 1.5, "max_resident_models": 1,
                "use_gpu": False, "data_dir": str(tmp_path / "data"),
                "models_dir": str(tmp_path / "models"), **system}
        return load_config(None, {"system": sysd, "tools": {"allow_network": False}})
    return _make


@pytest.fixture(scope="session")
def sample_project(tmp_path_factory):
    import make_sample_project
    out = tmp_path_factory.mktemp("proj") / "research_project"
    make_sample_project.main(str(out))
    return out


@pytest.fixture
def fake_llama_bin(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "llama-server"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {ROOT / 'tests' / 'fake_llama_server.py'} \"$@\"\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return exe
