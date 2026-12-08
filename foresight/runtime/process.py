"""Helpers for runtimes that run as a separate server process (llama-server, vllm)."""
from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path

import httpx

from .base import BackendUnavailable


def free_port(start: int, host: str = "127.0.0.1") -> int:
    for port in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise BackendUnavailable(f"no free port near {start}")


class ServerProcess:
    def __init__(self, cmd: list[str], log_path: Path, health_url: str, timeout_s: float):
        self.cmd = cmd
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "ab")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT)
        self._wait_ready(health_url, timeout_s)

    def _wait_ready(self, url: str, timeout_s: float):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log.close()
                tail = self.log_path.read_text(errors="replace")[-2000:]
                raise BackendUnavailable(f"server exited (code {self.proc.returncode}):\n{tail}")
            try:
                if httpx.get(url, timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise BackendUnavailable(f"server not ready after {timeout_s}s; see {self.log_path}")

    @property
    def pid(self) -> int:
        return self.proc.pid

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if not self._log.closed:
            self._log.close()
