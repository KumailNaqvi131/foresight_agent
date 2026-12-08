"""Download the configured GGUF models from Hugging Face into models_dir.

    python scripts/download_models.py                 # all llama.cpp models (~10 GB)
    python scripts/download_models.py planner embedder
    python scripts/download_models.py --list

Files that already exist with the right size are skipped. Downloads resume.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foresight.config import load_config  # noqa: E402


def files_for(spec):
    return [f for f in (spec.file, spec.mmproj) if f]


def remote_size(url: str) -> int:
    r = httpx.head(url, follow_redirects=True, timeout=30)
    r.raise_for_status()
    return int(r.headers.get("content-length", 0))


def download(url: str, dest: Path):
    total = remote_size(url)
    have = dest.stat().st_size if dest.exists() else 0
    if total and have == total:
        print(f"  ok      {dest.name} ({total / 1e9:.2f} GB)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        mode = "ab" if r.status_code == 206 else "wb"
        done = start if mode == "ab" else 0
        with open(part, mode) as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  ...     {dest.name}: {done / 1e9:.2f}/{total / 1e9:.2f} GB "
                          f"({100 * done / total:.0f}%)", end="", flush=True)
    part.rename(dest)
    print(f"\r  saved   {dest.name} ({done / 1e9:.2f} GB)" + " " * 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="model names (default: all with hf_repo)")
    ap.add_argument("--config")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    specs = {n: s for n, s in cfg.model_specs().items() if s.hf_repo}
    chosen = args.models or list(specs)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        if name not in specs:
            print(f"{name}: no hf_repo configured (skipped)")
            continue
        s = specs[name]
        print(f"{name}  ({s.hf_repo})")
        for f in files_for(s):
            url = f"https://huggingface.co/{s.hf_repo}/resolve/main/{f}"
            if args.list:
                print(f"  {url}")
            else:
                download(url, cfg.models_dir / f)
    if not args.list:
        print(f"\nModels are in {cfg.models_dir}. Run `foresight models` to check status.")


if __name__ == "__main__":
    main()
