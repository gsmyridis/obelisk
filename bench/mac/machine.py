"""The state of this Mac: what it is, and whether a measurement on it would be fair."""

from __future__ import annotations

import platform
import re
import subprocess
import time

THERMAL_LEVELS = ("nominal", "moderate", "heavy", "trapping", "sleeping")

IDLE_PERCENT = 30
"""GPU use without an engine above which something else must be running. Drawing the desktop showed
as up to 20% on the M4 Max this was written on."""


def _output(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout


def describe() -> dict[str, str | int]:
    """The hardware and the system."""
    displays = _output("system_profiler", "SPDisplaysDataType")
    cores = re.search(r"Total Number of Cores: (\d+)", displays)
    return {
        "chip": _output("sysctl", "-n", "machdep.cpu.brand_string").strip(),
        "gpu_cores": int(cores[1]) if cores else 0,
        "memory_bytes": int(_output("sysctl", "-n", "hw.memsize")),
        "macos": f"{platform.mac_ver()[0]} ({_output('sw_vers', '-buildVersion').strip()})",
    }


def conditions() -> dict[str, str | bool | int]:
    """What can change between two measurements."""
    thermal = _output("notifyutil", "-g", "com.apple.system.thermalpressurelevel")
    level = int(thermal.split()[-1])
    use = re.search(
        r'"Device Utilization %"=(\d+)',
        _output("ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"),
    )
    low_power = re.search(r"(?:lowpowermode|powermode)\s+(\d)", _output("pmset", "-g"))
    return {
        "battery_watts": round(_battery_watts(), 1),
        "power": "mains" if "AC Power" in _output("pmset", "-g", "batt") else "battery",
        "low_power_mode": bool(low_power and low_power[1] == "1"),
        "thermal": THERMAL_LEVELS[min(level, len(THERMAL_LEVELS) - 1)],
        "gpu_use_percent": int(use[1]) if use else -1,
    }


def _battery_watts() -> float:
    """What flows into the battery. Negative on mains if the charger is too weak for the load, and
    then the GPU slows down. The system updates it about twice a minute."""
    battery = _output("ioreg", "-rn", "AppleSmartBattery")
    current = re.search(r'"InstantAmperage" = (\d+)', battery)
    voltage = re.search(r'"Voltage" = (\d+)', battery)
    if not current or not voltage:
        return 0
    signed = int(current[1]) - (1 << 64 if int(current[1]) >> 63 else 0)
    return signed * int(voltage[1]) / 1e6


def wait_until_fair(timeout_s: float = 120) -> dict[str, str | bool | int]:
    """Waits until the machine is cool and the GPU idle, and returns its state.

    Raises:
        SystemExit: On battery or in Low Power Mode, or if it does not get there in time.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        now = conditions()
        if now["power"] != "mains" or now["low_power_mode"]:
            raise SystemExit(f"not benchmarking in this state: {now}")
        if now["thermal"] == "nominal" and int(now["gpu_use_percent"]) < IDLE_PERCENT:
            return now
        if time.monotonic() > deadline:
            raise SystemExit(f"the machine does not get cool and idle: {now}")
        time.sleep(1)
