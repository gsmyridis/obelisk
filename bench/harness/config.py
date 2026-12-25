"""Load and validate the benchmark config (TOML)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

KINDS = ("openai_server", "hf_torch", "obelisk", "mpk", "fake")
CHECKED_KINDS = ("obelisk", "mpk")  # compared with HuggingFace's tokens before they are timed

# Keys common to every backend table; everything else is a kind-specific option.
_COMMON_KEYS = {"kind", "env", "packages", "uv_args", "setup", "report_versions", "enabled"}


@dataclass(frozen=True)
class Workload:
    models: list[str]
    batch_sizes: list[int]
    prompt_len: int
    decode_len: int
    warmup: int
    repeats: int
    max_model_len: int
    seed: int
    worker_timeout_s: int


@dataclass(frozen=True)
class Backend:
    name: str
    kind: str
    env: str  # venv name under envs/; several backends may share one
    packages: list[str]
    uv_args: list[str]  # extra `uv pip install` arguments, such as an index
    setup: str | None  # script that finishes the venv, for engines built from source
    report_versions: list[str]
    options: dict[str, Any]  # kind-specific keys (command, compile, step_ms, ...)
    enabled: bool

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Config:
    path: Path
    workload: Workload
    backends: list[Backend]
    pod: dict[str, Any]

    def select(self, names: list[str] | None) -> list[Backend]:
        """Backends to run: the named ones (even if disabled), else every enabled one."""
        if not names:
            return [b for b in self.backends if b.enabled]
        by_name = {b.name: b for b in self.backends}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            raise SystemExit(f"unknown backend(s) {unknown}; known: {sorted(by_name)}")
        return [by_name[n] for n in names]

    def envs(self, backends: list[Backend]) -> dict[str, Backend]:
        """venv name -> a backend that says what goes in it (fake needs no venv)."""
        needed = [b for b in backends if b.kind != "fake"]
        if any(b.kind in CHECKED_KINDS for b in backends):
            needed.append(self.reference())
        return {b.env: b for b in needed}

    def reference(self) -> Backend:
        """The backend whose venv generates the tokens that a compiler is checked against."""
        found = next((b for b in self.backends if b.kind == "hf_torch"), None)
        if found is None:
            raise SystemExit("config error: obelisk and mpk backends need an hf_torch one to be checked against")
        return found


def load(path: str | Path) -> Config:
    path = Path(path)
    raw = tomllib.loads(path.read_text())

    w = raw["workload"]
    workload = Workload(
        models=list(w["models"]),
        batch_sizes=sorted(int(b) for b in w["batch_sizes"]),
        prompt_len=int(w["prompt_len"]),
        decode_len=int(w["decode_len"]),
        warmup=int(w.get("warmup", 2)),
        repeats=int(w.get("repeats", 5)),
        max_model_len=int(w["max_model_len"]),
        seed=int(w.get("seed", 0)),
        worker_timeout_s=int(w.get("worker_timeout_s", 5400)),
    )
    _check(workload.decode_len >= 2, "decode_len must be >= 2 (TPOT subtracts a 1-token run)")
    _check(workload.repeats >= 1, "repeats must be >= 1")
    _check(all(b >= 1 for b in workload.batch_sizes), "batch sizes must be positive")
    _check(
        workload.prompt_len + workload.decode_len <= workload.max_model_len,
        "prompt_len + decode_len exceeds max_model_len",
    )

    backends = []
    for name, b in raw.get("backends", {}).items():
        kind = b.get("kind")
        _check(kind in KINDS, f"backend {name!r}: kind must be one of {KINDS}, got {kind!r}")
        if kind == "openai_server":
            _check("command" in b, f"backend {name!r}: openai_server needs `command`")
        if kind == "obelisk":
            _check(b.get("launch") in ("megakernel", "separate"),
                   f"backend {name!r}: `launch` must be \"megakernel\" or \"separate\"")
        if kind == "mpk":
            for key in ("demo", "batched_tokens", "max_seq_length"):
                _check(key in b, f"backend {name!r}: mpk needs `{key}`")
            _check(all(b["batched_tokens"].get(str(n), 0) >= n for n in workload.batch_sizes),
                   f"backend {name!r}: `batched_tokens` needs at least one token per sequence for every batch size")
            _check(b["max_seq_length"] >= workload.prompt_len + workload.decode_len,
                   f"backend {name!r}: prompt_len + decode_len exceeds `max_seq_length`")
        if kind in CHECKED_KINDS:
            for key in ("check_margin", "request_timeout_s"):
                _check(key in b, f"backend {name!r}: {kind} needs `{key}`")
        backends.append(
            Backend(
                name=name,
                kind=kind,
                env=b.get("env", name),
                packages=list(b.get("packages", [])),
                uv_args=list(b.get("uv_args", [])),
                setup=b.get("setup"),
                report_versions=list(b.get("report_versions", [])),
                options={k: v for k, v in b.items() if k not in _COMMON_KEYS},
                enabled=bool(b.get("enabled", True)),
            )
        )

    # A shared venv is installed once, so its backends must agree on what goes in it.
    seen: dict[str, Backend] = {}
    for b in backends:
        if b.kind == "fake":
            continue
        other = seen.setdefault(b.env, b)
        _check(
            sorted(other.packages) == sorted(b.packages) and other.uv_args == b.uv_args
            and other.setup == b.setup,
            f"backends {other.name!r} and {b.name!r} share env {b.env!r} but list different packages",
        )

    return Config(path=path, workload=workload, backends=backends, pod=raw.get("pod", {}))


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"config error: {msg}")
