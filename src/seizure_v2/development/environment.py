"""Read-only host checks. A matching runtime never grants permission to train."""
import importlib.metadata as metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
import torch

VERSIONS = {"torch": "2.11.0+cu128", "numpy": "2.0.2",
            "scikit-learn": "1.6.1", "pyedflib": "0.1.42"}
GIB = 2**30


def pressure():
    if sys.platform == "darwin":
        try:
            return int(subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                stderr=subprocess.DEVNULL, timeout=2))
        except (ValueError, subprocess.SubprocessError):
            return None
    return None


def memory():
    return {"rss_mib": round(psutil.Process().memory_info().rss / 2**20, 2),
            "available_mib": round(psutil.virtual_memory().available / 2**20),
            "swap_mib": round(psutil.swap_memory().used / 2**20), "pressure": pressure()}


def inspect_host(work=None):
    path = Path(work or os.environ.get("EEG_WORK_DIR", ".")).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Work path must be an existing directory")
    packages = {}
    for name in [*VERSIONS, "scipy", "ipykernel", "pandas", "matplotlib"]:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            gpus.append({"name": prop.name, "sm": f"{prop.major}{prop.minor}",
                         "vram": prop.total_memory, "free_vram": torch.cuda.mem_get_info(i)[0]})
    driver = None
    if gpus and shutil.which("nvidia-smi"):
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, timeout=4).strip().splitlines()
        except subprocess.SubprocessError:
            pass
    return {"python": platform.python_version(), "os": platform.system(),
            "arch": platform.machine(), "packages": packages, "cpu_count": os.cpu_count(),
            "affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "ram": psutil.virtual_memory().total, "memory": memory(),
            "free_disk": shutil.disk_usage(path).free, "home_free": shutil.disk_usage(Path.home()).free,
            "mps": torch.backends.mps.is_available(), "mps_built": torch.backends.mps.is_built(),
            "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1",
            "cuda": torch.version.cuda, "driver": driver, "gpus": gpus,
            "arch_list": torch.cuda.get_arch_list() if gpus else [],
            "kaggle_hint": Path("/kaggle/working").is_dir() and "KAGGLE_KERNEL_RUN_TYPE" in os.environ,
            "scientific_execution": False}


def cuda_issues(host):
    """Conservative single-visible-T4 screen for a proposed *synthetic* probe."""
    issues = [k for k, v in VERSIONS.items() if host["packages"].get(k) != v]
    if host["python"] != "3.12.13":
        issues.append("Python patch differs from the reference")
    if (host["os"], host["arch"]) != ("Linux", "x86_64"):
        issues.append("Linux x86_64 required")
    if host["cuda"] != "12.8" or "sm_75" not in host["arch_list"]:
        issues.append("cu128 with sm_75 required")
    if not host["driver"]:
        issues.append("driver unknown")
    else:
        try:
            if any(tuple(map(int, d.split("."))) < (525, 60, 13) for d in host["driver"]):
                issues.append("driver below the reference minimum")
        except ValueError:
            issues.append("unrecognized driver")
    if len(host["gpus"]) != 1 or host["gpus"][0]["name"] not in ("Tesla T4", "NVIDIA T4"):
        issues.append("require one visible T4")
    elif host["gpus"][0]["sm"] != "75" or host["gpus"][0]["free_vram"] < 2 * GIB:
        issues.append("incompatible capability or insufficient probe memory")
    if host["free_disk"] < GIB:
        issues.append("less than 1 GiB for synthetic tests")
    return issues
