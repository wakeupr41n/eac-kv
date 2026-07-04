#!/usr/bin/env python3
"""Preflight checks for rented GPU machines before running experiments."""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path


REQUIRED_PACKAGES = ["torch", "transformers", "datasets", "numpy", "scipy"]


def _cuda_driver_info() -> dict:
    """Check the CUDA Driver API independently of PyTorch.

    ``nvidia-smi`` can work through NVML even when CUDA compute context
    creation fails. Calling ``cuInit`` catches that failure mode directly.
    """

    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        return {"available": False, "cuinit_code": None, "error": str(exc)}
    try:
        code = int(libcuda.cuInit(0))
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "cuinit_code": None, "error": str(exc)}
    return {"available": code == 0, "cuinit_code": code, "error": None if code == 0 else f"cuInit returned {code}"}


def _package_versions() -> tuple[dict[str, str | None], list[str]]:
    versions = {}
    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            versions[name] = None
            missing.append(name)
    return versions, missing


def _torch_info() -> dict:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}
    gpus = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append({
                "index": idx,
                "name": props.name,
                "total_vram_gb": round(props.total_memory / 1e9, 2),
                "capability": f"{props.major}.{props.minor}",
            })
    return {
        "available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_count": len(gpus),
        "gpus": gpus,
    }


def _git_info() -> dict:
    def run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return None
    return {
        "branch": run(["git", "branch", "--show-current"]),
        "commit": run(["git", "rev-parse", "--short", "HEAD"]),
        "status_short": run(["git", "status", "--short"]),
    }


def run_preflight(*, require_gpu: bool, min_vram_gb: float, result_dir: str) -> dict:
    versions, missing = _package_versions()
    cuda_driver = _cuda_driver_info()
    torch_info = _torch_info()
    disk = shutil.disk_usage(os.getcwd())
    result_root = Path(result_dir)
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    failures = []
    if missing:
        failures.append(f"missing packages: {', '.join(missing)}")
    if require_gpu and not cuda_driver.get("available"):
        failures.append(f"CUDA Driver API is unavailable: {cuda_driver.get('error')}")
    if require_gpu and not torch_info.get("available"):
        failures.append("CUDA GPU is required but torch.cuda.is_available() is false")
    if torch_info.get("available"):
        max_vram = max((gpu["total_vram_gb"] for gpu in torch_info.get("gpus", [])), default=0.0)
        if max_vram < min_vram_gb:
            failures.append(f"max GPU VRAM {max_vram:.1f}GB is below required {min_vram_gb:.1f}GB")
    if disk.free / 1e9 < 50:
        failures.append("less than 50GB free disk in working directory")
    return {
        "ok": not failures,
        "failures": failures,
        "packages": versions,
        "cuda_driver": cuda_driver,
        "torch": torch_info,
        "disk": {
            "cwd": os.getcwd(),
            "free_gb": round(disk.free / 1e9, 2),
            "total_gb": round(disk.total / 1e9, 2),
        },
        "paths": {
            "result_dir": str(result_root),
            "hf_home": hf_home,
        },
        "git": _git_info(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--min-vram-gb", type=float, default=24.0)
    parser.add_argument("--result-dir", default=os.environ.get("RESULT_DIR", "./results/redesign_gpu"))
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = run_preflight(require_gpu=args.require_gpu, min_vram_gb=args.min_vram_gb, result_dir=args.result_dir)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
