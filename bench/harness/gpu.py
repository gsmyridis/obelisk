"""GPU profiles, the GPU of this machine, and the memory in use on it.

A profile (configs/gpus.toml) holds what nvidia-smi cannot tell: the peak HBM bandwidth that the
roofline divides by, the number of SMs, and what a machine with that GPU must offer.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import threading
import tomllib
from dataclasses import asdict, dataclass
from typing import Self

from .config import CONFIGS

# =======================================================================
# PROFILES
# =======================================================================


@dataclass(frozen=True)
class GpuProfile:
    """One entry of configs/gpus.toml, with the defaults filled in."""

    profile: str
    name: str
    architecture: str
    hbm_bandwidth: float
    min_driver: str
    min_cuda: str
    disk_gb: int
    ram_gb: int
    sm_count: int | None = None


OBELISK_TARGETS = {"sm_90a": "hopper", "sm_100a": "blackwell"}
"""The target that Obelisk compiles for, by the architecture of the GPU."""


def load_profiles() -> dict[str, GpuProfile]:
    """Every profile by its key in gpus.toml."""
    raw = tomllib.loads((CONFIGS / "gpus.toml").read_text())
    return {
        key: GpuProfile(profile=key, **{**raw["defaults"], **table})
        for key, table in raw["gpus"].items()
    }


def profile_of(gpu_name: str) -> GpuProfile | None:
    """The profile of a GPU by the name that nvidia-smi prints."""
    return next((p for p in load_profiles().values() if p.name == gpu_name), None)


# =======================================================================
# THIS MACHINE
# =======================================================================

_QUERY = "name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit"


def describe_system() -> dict:
    """The machine, its first GPU and that GPU's profile, as recorded in system.json."""
    system: dict = {
        "host": platform.node(),
        "platform": platform.platform(),
        "gpu": None,
    }
    if not shutil.which("nvidia-smi"):
        return system
    rows = _nvidia_smi(_QUERY)
    name, driver, memory_mib, sm_mhz, memory_mhz, power_w = (
        x.strip() for x in rows[0].split(",")
    )
    header = subprocess.run(
        ["nvidia-smi"], check=False, capture_output=True, text=True
    ).stdout
    cuda = re.search(r"CUDA Version:\s*(\S+)", header)
    profile = profile_of(name)
    system["gpu"] = {
        "name": name,
        "count": len(rows),
        "driver": driver,
        "cuda_driver_api": cuda.group(1) if cuda else None,
        "memory_mib": int(float(memory_mib)),
        "max_sm_clock_mhz": int(float(sm_mhz)),
        "max_mem_clock_mhz": int(float(memory_mhz)),
        "power_limit_w": float(power_w),
        "peak_hbm_bw": profile and profile.hbm_bandwidth,
        "profile": profile and asdict(profile),
    }
    return system


def _nvidia_smi(query: str) -> list[str]:
    command = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    return (
        subprocess.run(command, capture_output=True, text=True, check=True)
        .stdout.strip()
        .splitlines()
    )


class GpuMemorySampler:
    """The most memory seen in use on the first GPU while entered.

    It counts every process, because an engine may spread over several. That is the engine's own
    use, since the harness runs one engine at a time on a GPU that was idle before.
    """

    # Engines allocate what they need once and keep it, so a slow poll does not miss the peak.
    PERIOD_S = 0.5

    def __init__(self) -> None:
        self.peak_bytes: int | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def __enter__(self) -> Self:
        if shutil.which("nvidia-smi"):
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        if self._thread.is_alive():
            self._thread.join()

    def _poll(self) -> None:
        while True:
            try:
                used = (
                    int(_nvidia_smi("memory.used")[0]) << 20
                )  # nvidia-smi counts in MiB
            except (subprocess.CalledProcessError, ValueError, IndexError):
                return  # the metric stays None rather than wrong
            self.peak_bytes = max(self.peak_bytes or 0, used)
            if self._done.wait(self.PERIOD_S):
                return
