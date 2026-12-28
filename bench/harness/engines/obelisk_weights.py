"""The weights of a megakernel on disk: converted once per machine, then only mapped.

`obelisk.pipelines` knows how the parameters of a model follow from its HuggingFace checkpoint.
Here the result is kept as one `.npy` file per array, because every batch size loads all of them
in a driver process of its own.
"""

from __future__ import annotations

import inspect
import json
import struct
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
from obelisk.nn import rope
from obelisk.pipelines.architectures.decoder_common import weight_adapters
from obelisk.pipelines.architectures.llama3 import Llama3Config
from obelisk.pipelines.architectures.qwen3 import Qwen3Config

CONFIGS = {config.architecture: config for config in (Llama3Config, Qwen3Config)}


class SafetensorsCheckpoint(Mapping[str, np.ndarray]):
    """The bf16 tensors of a downloaded checkpoint, memory-mapped.

    Numpy has no bf16, so each is the uint16 array of its bits.
    """

    def __init__(self, snapshot: Path) -> None:
        self._tensors: dict[str, tuple[Path, int, tuple[int, ...]]] = {}
        for path in sorted(snapshot.glob("*.safetensors")):
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if meta["dtype"] != "BF16":
                    raise RuntimeError(
                        f"{name} is {meta['dtype']}; the megakernel expects BF16"
                    )
                start = 8 + n + meta["data_offsets"][0]
                self._tensors[name] = (path, start, tuple(meta["shape"]))

    def __getitem__(self, name: str) -> np.ndarray:
        path, offset, shape = self._tensors[name]
        return np.memmap(path, dtype=np.uint16, mode="r", offset=offset, shape=shape)

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)


class ConvertedWeights(Mapping[str, np.ndarray]):
    """The arrays that `convert` wrote, each read when it is asked for."""

    def __init__(self, directory: Path) -> None:
        self._paths = {path.stem: path for path in directory.glob("*.npy")}

    def __getitem__(self, name: str) -> np.ndarray:
        return np.load(self._paths[name], mmap_mode="r")

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)


def convert(manifest: dict, snapshot: Path, out: Path) -> None:
    """Writes every array that the megakernel of `manifest` loads, unless `out` has them already.

    Raises:
        ValueError: If the megakernel was compiled for other hyperparameters than the checkpoint's.
    """
    max_seq_len = manifest["max_seq_len"]
    stamp = out / ".complete"
    # The code is part of it, so that a machine that is used again does not keep the arrays of an
    # older conversion.
    code = [inspect.getsource(module) for module in (weight_adapters, rope)]
    want = json.dumps([snapshot.name, max_seq_len, manifest["config"], code])
    if stamp.exists() and stamp.read_text() == want:
        return
    config = CONFIGS[manifest["architecture"]].from_dict(manifest["config"])
    config.check_checkpoint(json.loads((snapshot / "config.json").read_text()))
    out.mkdir(parents=True, exist_ok=True)
    for stale in [stamp, *out.glob("*.npy")]:
        stale.unlink(missing_ok=True)
    checkpoint = SafetensorsCheckpoint(snapshot)
    arrays = weight_adapters.convert_state_dict(
        checkpoint, config, max_seq_len=max_seq_len
    )
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", np.ascontiguousarray(array))
    stamp.write_text(want)
