"""Backend adapters. Each one satisfies `protocol.Generator` plus start()/stop()/describe().

Imports are lazy: a worker only imports its own backend, so the torch venv never needs
vLLM and the vLLM venv never needs this repo's torch pin.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def make(job: dict[str, Any], log_dir: Path):
    backend, w = job["backend"], job["workload"]
    opts, model = backend["options"], job["model"]
    if backend["kind"] == "openai_server":
        from .openai_server import OpenAIServer

        return OpenAIServer(
            command=opts["command"],
            model=model,
            max_batch=max(w["batch_sizes"]),
            max_model_len=w["max_model_len"],
            log_path=log_dir / f"{backend['name']}__{model.replace('/', '--')}.server.log",
            request_extra=opts.get("request_extra", {}),
            startup_timeout_s=opts.get("startup_timeout_s", 1800),
        )
    if backend["kind"] == "hf_torch":
        from .hf_torch import HFTorch

        return HFTorch(model=model, compile=bool(opts.get("compile", False)))
    if backend["kind"] == "obelisk":
        from .obelisk import Obelisk

        return Obelisk(
            model=model,
            launch=opts["launch"],
            batches=w["batch_sizes"],
            max_model_len=w["max_model_len"],
            check_margin=opts["check_margin"],
            request_timeout_s=opts["request_timeout_s"],
            bench_root=Path(__file__).resolve().parents[2],
            hf_home=Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")),
            log_path=log_dir / f"{backend['name']}__{model.replace('/', '--')}.driver.log",
        )
    if backend["kind"] == "mpk":
        from .mpk import MPK

        return MPK(
            model=model,
            demo=opts["demo"],
            demo_flags=opts.get("demo_flags", []),
            batched_tokens=opts["batched_tokens"],
            max_seq_length=opts["max_seq_length"],
            check_margin=opts["check_margin"],
            request_timeout_s=opts["request_timeout_s"],
            bench_root=Path(__file__).resolve().parents[2],
            env=backend["env"],
            log_path=log_dir / f"{backend['name']}__{model.replace('/', '--')}.driver.log",
        )
    if backend["kind"] == "fake":
        from .fake import Fake

        return Fake(**{k: v for k, v in opts.items() if k in Fake.OPTIONS})
    raise ValueError(f"unknown backend kind {backend['kind']!r}")
