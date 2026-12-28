"""GPU profiles, the GPU of this machine, and its memory, clocks and throttling.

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


@dataclass(frozen=True)
class GpuSample:
    """The first GPU at one moment. What the driver does not report is None."""

    memory_bytes: int
    sm_clock_mhz: float | None
    memory_clock_mhz: float | None
    power_w: float | None


class GpuSampler:
    """Samples the first GPU while entered.

    The memory counts every process, because an engine may spread over several. That is the engine's
    own use, since the harness runs one engine at a time on a GPU that was idle before.
    """

    # Engines allocate what they need once and keep it, so a slow poll does not miss the peak.
    PERIOD_S = 0.5

    def __init__(self) -> None:
        self.samples: list[GpuSample] = []
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    @property
    def peak_memory_bytes(self) -> int | None:
        """The most memory seen in use, or None without samples."""
        return max((s.memory_bytes for s in self.samples), default=None)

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
                row = _nvidia_smi("memory.used,clocks.sm,clocks.mem,power.draw")[0]
                memory, *rest = row.split(",")
                memory_bytes = int(memory) << 20  # nvidia-smi counts in MiB
                sm, mem, power = (_number(field) for field in rest)
            except (subprocess.CalledProcessError, ValueError, IndexError):
                return  # the metrics stay None rather than wrong
            self.samples.append(GpuSample(memory_bytes, sm, mem, power))
            if self._done.wait(self.PERIOD_S):
                return


def _number(field: str) -> float | None:
    """A field of nvidia-smi, which prints `[N/A]` for what the GPU does not report."""
    try:
        return float(field)
    except ValueError:
        return None


THROTTLE_REASONS = (
    "sw_power_cap",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
)


def throttle_counters() -> dict[str, int] | None:
    """For how many microseconds each reason has lowered the clocks of the first GPU so far, or None
    if the driver does not say.

    The driver counts by itself, so reading the counters before and after a measurement covers
    all of it without disturbing it.
    """
    if not shutil.which("nvidia-smi"):
        return None
    query = ",".join(f"clocks_event_reasons_counters.{r}" for r in THROTTLE_REASONS)
    try:
        counts = [int(field) for field in _nvidia_smi(query)[0].split(",")]
        return dict(zip(THROTTLE_REASONS, counts, strict=True))
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return None
