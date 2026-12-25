"""GPU identity and datasheet peak HBM bandwidth (the roofline denominator)."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess

# Datasheet peak, bytes/s, keyed by the name nvidia-smi prints. Achievable is ~90% of this,
# so even a perfect kernel shows < 100% of roofline.
PEAK_HBM_BW = {
    "NVIDIA H100 80GB HBM3": 3.35e12,  # SXM5
    "NVIDIA H100 PCIe": 2.0e12,
    "NVIDIA H100 NVL": 3.9e12,
    "NVIDIA H200": 4.8e12,
    "NVIDIA B200": 8.0e12,
    "NVIDIA A100-SXM4-80GB": 2.039e12,
    "NVIDIA A100-SXM4-40GB": 1.555e12,
    "NVIDIA A100 80GB PCIe": 1.935e12,
    "NVIDIA L40S": 0.864e12,
    "NVIDIA GeForce RTX 4090": 1.008e12,
}

_QUERY = "name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit"


def collect() -> dict:
    info: dict = {"host": platform.node(), "platform": platform.platform(), "gpu": None}
    if not shutil.which("nvidia-smi"):
        return info
    rows = subprocess.run(
        ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()
    name, driver, mem_mib, sm_mhz, mem_mhz, power_w = (x.strip() for x in rows[0].split(","))
    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cuda = re.search(r"CUDA Version:\s*(\S+)", header)
    info["gpu"] = {
        "name": name,
        "count": len(rows),
        "driver": driver,
        "cuda_driver_api": cuda.group(1) if cuda else None,
        "memory_mib": int(float(mem_mib)),
        "max_sm_clock_mhz": int(float(sm_mhz)),
        "max_mem_clock_mhz": int(float(mem_mhz)),
        "power_limit_w": float(power_w),
        "peak_hbm_bw": PEAK_HBM_BW.get(name),
    }
    return info
