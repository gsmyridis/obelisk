"""The workloads and engines declared in configs/, loaded and validated.

A workload says what is decoded and how often it is timed; an engine says what decodes it.
They are separate files, so that a new workload runs on every engine and the other way round.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent.parent
CONFIGS = BENCH_DIR / "configs"

REFERENCE_LEN = 3328
"""Positions of the reference sequences that a checked engine must reproduce. It covers the longest
workload, `context`: a check of the first positions says nothing about a full KV cache."""


MIXED_SHARES = (8, 4, 2, 1)
"""How the prompt tokens of a batch are divided among each four of its sequences, if their lengths
are mixed. An SM that computes attention for the first has 8 times the work of one for the last.
Chosen as a clearly uneven batch, not measured from real requests."""


def slug(model: str) -> str:
    """The name of a HuggingFace model as one path component."""
    return model.replace("/", "--")


# =======================================================================
# WORKLOAD
# =======================================================================


@dataclass(frozen=True)
class Case:
    """One combination of batch size and prompt length, which is timed by itself."""

    batch: int
    prompt_len: int
    """The average over the batch, see `Workload.prompt_lengths`."""


@dataclass(frozen=True)
class Workload:
    """What is decoded: batches of random prompts, always by the same number of tokens."""

    models: list[str]
    batch_sizes: list[int]
    prompt_lens: list[int]
    decode_len: int
    max_model_len: int
    seed: int
    warmup: int
    """The fewest repetitions to discard. More follow until the times are stable, see `measure.py`.
    With 0 there is no warmup."""
    repeats: int
    latency_repeats: int
    engine_timeout_s: int
    """For one start of one engine on one model."""
    rounds: int = 1
    """How often every engine is started, in reverse order in every other round."""
    mixed_lengths: bool = False
    """Whether the prompts of a batch differ in length. Their average is still the prompt length."""
    engines: list[str] | None = None
    """The engines to run if the command line names none, default every enabled one."""

    @property
    def longest_sequence(self) -> int:
        """Prompt and output of the longest sequence of all cases, in tokens."""
        lengths = (
            self.prompt_lengths(b, p)
            for b in self.batch_sizes
            for p in self.prompt_lens
        )
        return max(map(max, lengths)) + self.decode_len

    def prompt_lengths(self, batch: int, prompt_len: int) -> list[int]:
        """The length of each prompt of a batch whose average is `prompt_len`."""
        if not self.mixed_lengths:
            return [prompt_len] * batch
        shares = len(MIXED_SHARES)
        four = [prompt_len * shares * s // sum(MIXED_SHARES) for s in MIXED_SHARES]
        return four * (batch // shares)

    def __post_init__(self) -> None:
        _check(self.rounds >= 1, "rounds must be >= 1")
        _check(
            bool(self.prompt_lens) and min(self.prompt_lens) >= 1,
            "prompt lengths must be positive",
        )
        _check(
            self.decode_len >= 2,
            "decode_len must be >= 2: the differential TPOT subtracts a 1-token run",
        )
        _check(self.repeats >= 1, "repeats must be >= 1")
        _check(
            min(self.warmup, self.latency_repeats) >= 0,
            "warmup and latency_repeats must not be negative",
        )
        _check(all(b >= 1 for b in self.batch_sizes), "batch sizes must be positive")
        if self.mixed_lengths:
            shares, total = len(MIXED_SHARES), sum(MIXED_SHARES)
            _check(
                all(b % shares == 0 for b in self.batch_sizes),
                f"mixed_lengths needs batch sizes that are multiples of {shares}",
            )
            _check(
                all(p * shares % total == 0 for p in self.prompt_lens),
                f"mixed_lengths needs prompt lengths that are multiples of {total}",
            )
        _check(
            self.longest_sequence <= self.max_model_len,
            "prompt length + decode_len > max_model_len",
        )

    @classmethod
    def load(cls, path: Path) -> Workload:
        if not path.exists():
            known = sorted(p.stem for p in (CONFIGS / "workloads").glob("*.toml"))
            raise SystemExit(f"no workload {path}; known: {known}")
        return _build(cls, tomllib.loads(path.read_text()), f"workload {path.stem!r}")


# =======================================================================
# ENGINES
# =======================================================================


@dataclass(frozen=True)
class ServerOptions:
    """An engine behind an OpenAI-compatible server."""

    command: str
    request_extra: dict[str, Any] = field(default_factory=dict)
    startup_timeout_s: int = 1800


@dataclass(frozen=True)
class HuggingFaceOptions:
    """Transformers in-process, eager or with `torch.compile`."""

    compile: bool


@dataclass(frozen=True)
class ObeliskOptions:
    """A megakernel that Obelisk generated."""

    launch: str
    check_margin: float
    request_timeout_s: float
    profile: bool = False
    """Whether the megakernel records when its Tasks run. That costs time."""

    def __post_init__(self) -> None:
        _check(
            self.launch in ("megakernel", "separate"),
            'obelisk: `launch` must be "megakernel" or "separate"',
        )
        _check(
            not (self.profile and self.launch == "separate"),
            "obelisk: only a megakernel has a `profile`",
        )

    def artifact(self, batch: int) -> str:
        """The directory of the megakernel for a batch size, among those of its model."""
        return f"b{batch}-profile" if self.profile else f"b{batch}"


@dataclass(frozen=True)
class MpkOptions:
    """MPK's own Qwen3 demo."""

    demo: str
    batched_tokens: dict[str, int]
    max_seq_length: int
    check_margin: float
    request_timeout_s: float
    demo_flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MegakittensOptions:
    """The Llama demo of MegaKittens."""

    models: list[str]
    """The models that its kernels are written for."""
    check_margin: float
    request_timeout_s: float


@dataclass(frozen=True)
class FakeOptions:
    """The timing model of the simulated engine."""

    step_ms: float
    per_sequence_ms: float
    prefill_ms: float


EngineOptions = (
    ServerOptions
    | HuggingFaceOptions
    | ObeliskOptions
    | MpkOptions
    | MegakittensOptions
    | FakeOptions
)

_OPTIONS: dict[str, type[EngineOptions]] = {
    "openai_server": ServerOptions,
    "huggingface": HuggingFaceOptions,
    "obelisk": ObeliskOptions,
    "mpk": MpkOptions,
    "megakittens": MegakittensOptions,
    "fake": FakeOptions,
}


@dataclass(frozen=True)
class EngineConfig:
    """One engine under test and how to install it."""

    name: str
    kind: str
    options: EngineOptions
    env: str
    """Its venv under envs/. Several engines may share one."""
    packages: list[str] = field(default_factory=list)
    uv_args: list[str] = field(default_factory=list)
    install_script: str | None = None
    report_versions: list[str] = field(default_factory=list)
    architectures: list[str] | None = None
    """The GPU architectures it runs on. None means all of them."""
    enabled: bool = True

    @property
    def is_checked(self) -> bool:
        """Whether it must reproduce HuggingFace's tokens before it is timed."""
        return isinstance(
            self.options, (ObeliskOptions, MpkOptions, MegakittensOptions)
        )

    def check_workload(self, workload: Workload) -> None:
        """Fails if the engine cannot run the workload, before anything is installed or billed."""
        _check(
            not workload.mixed_lengths
            or isinstance(self.options, (ObeliskOptions, ServerOptions, FakeOptions)),
            f"engine {self.name!r} needs prompts of one length; leave it out with --engines",
        )
        if isinstance(self.options, ObeliskOptions):
            _check(
                workload.longest_sequence <= REFERENCE_LEN,
                f"engine {self.name!r}: prompt length + decode_len exceeds REFERENCE_LEN, "
                "so its output could not be checked",
            )
        if isinstance(self.options, MegakittensOptions):
            _check(
                set(workload.models) <= set(self.options.models),
                f"engine {self.name!r} only runs {self.options.models}; "
                "leave it out with --engines",
            )
            _check(
                workload.batch_sizes == [1],
                f"engine {self.name!r} only runs batch 1; use a workload without others",
            )
        if isinstance(self.options, MpkOptions):
            _check(
                all("Qwen3" in model for model in workload.models),
                f"engine {self.name!r} only runs Qwen3; leave it out with --engines",
            )
            budget = self.options.batched_tokens
            _check(
                all(budget.get(str(b), 0) >= b for b in workload.batch_sizes),
                f"engine {self.name!r}: `batched_tokens` needs a token per sequence "
                "for every batch size",
            )
            _check(
                self.options.max_seq_length >= workload.longest_sequence,
                f"engine {self.name!r}: prompt length + decode_len exceeds `max_seq_length`",
            )


@dataclass(frozen=True)
class EngineCatalog:
    """The declared engines, and the Python version of their venvs."""

    python: str
    engines: dict[str, EngineConfig]

    @classmethod
    def load(cls, path: Path) -> EngineCatalog:
        raw = tomllib.loads(path.read_text())
        engines = {name: _engine(name, table) for name, table in raw["engines"].items()}
        # A shared venv is installed once, so its engines must agree on what goes in it.
        first: dict[str, EngineConfig] = {}
        for engine in engines.values():
            other = first.setdefault(engine.env, engine)
            _check(
                (sorted(other.packages), other.uv_args, other.install_script)
                == (sorted(engine.packages), engine.uv_args, engine.install_script),
                f"engines {other.name!r} and {engine.name!r} share env {engine.env!r} "
                "but list different packages",
            )
        return cls(raw["python"], engines)

    def select(self, names: list[str] | None) -> list[EngineConfig]:
        """The named engines, even if disabled, or else every enabled one."""
        if not names:
            return [e for e in self.engines.values() if e.enabled]
        if unknown := [n for n in names if n not in self.engines]:
            raise SystemExit(
                f"unknown engine(s) {unknown}; known: {sorted(self.engines)}"
            )
        return [self.engines[n] for n in names]

    def reference_engine(self) -> EngineConfig:
        """The engine whose venv generates the tokens that the checked engines must reproduce."""
        for engine in self.engines.values():
            if engine.kind == "huggingface":
                return engine
        raise SystemExit(
            "config error: the checked engines need a huggingface engine to be checked against"
        )


def _engine(name: str, table: dict[str, Any]) -> EngineConfig:
    what, kind = f"engine {name!r}", table.get("kind")
    _check(
        kind in _OPTIONS,
        f"{what}: kind must be one of {sorted(_OPTIONS)}, got {kind!r}",
    )
    common = {f.name for f in fields(EngineConfig)} - {"name", "options"}
    options = _build(
        _OPTIONS[kind], {k: v for k, v in table.items() if k not in common}, what
    )
    return _build(
        EngineConfig,
        {
            "env": name,
            **{k: v for k, v in table.items() if k in common},
            "name": name,
            "options": options,
        },
        what,
    )


# =======================================================================
# MODELS
# =======================================================================


def pinned_revision(model: str) -> str:
    """The commit of a model's repository on HuggingFace that is benchmarked."""
    revisions = tomllib.loads((CONFIGS / "models.toml").read_text())["revisions"]
    _check(model in revisions, f"configs/models.toml has no revision of {model!r}")
    return revisions[model]


# =======================================================================
# HELPERS
# =======================================================================


def _build[T](cls: type[T], table: Mapping[str, Any], what: str) -> T:
    try:
        return cls(**table)
    except TypeError as error:  # a missing or unknown key
        raise SystemExit(
            f"config error: {what}: {str(error).partition('() ')[2] or error}"
        ) from error


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"config error: {message}")
