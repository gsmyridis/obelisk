"""Engine adapters: one subclass of `measure.Engine` per kind of engine.

Imports are lazy: a worker only imports its own adapter, so no venv needs another engine's packages.
"""

from __future__ import annotations

from pathlib import Path

from ..config import (
    EngineConfig,
    FakeOptions,
    HuggingFaceOptions,
    MegakittensOptions,
    MpkOptions,
    ObeliskOptions,
    ServerOptions,
    Workload,
)
from ..measure import Engine


def create(
    config: EngineConfig, model: str, workload: Workload, log_stem: Path
) -> Engine:
    """The adapter of an engine. It logs to files whose path starts with `log_stem`."""
    match config.options:
        case ServerOptions() as options:
            from .openai_server import ServerEngine

            return ServerEngine(
                options,
                model,
                workload,
                log_stem.with_name(log_stem.name + ".server.log"),
            )
        case HuggingFaceOptions() as options:
            from .huggingface import HuggingFaceEngine

            return HuggingFaceEngine(options, model)
        case ObeliskOptions() as options:
            from .obelisk import ObeliskEngine

            return ObeliskEngine(
                options,
                model,
                workload,
                log_stem.with_name(log_stem.name + ".driver.log"),
            )
        case MpkOptions() as options:
            from .mpk import MpkEngine

            return MpkEngine(
                options,
                model,
                config.env,
                log_stem.with_name(log_stem.name + ".driver.log"),
            )
        case MegakittensOptions() as options:
            from .megakittens import MegakittensEngine

            return MegakittensEngine(
                options,
                model,
                workload,
                config.env,
                log_stem.with_name(log_stem.name + ".driver.log"),
            )
        case FakeOptions() as options:
            from .fake import FakeEngine

            return FakeEngine(options)
