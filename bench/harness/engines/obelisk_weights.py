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
from obelisk import affine4, mxfp4
from obelisk.arrays import to_bf16
from obelisk.nn import rope
from obelisk.pipelines.architectures.decoder_common import weight_adapters
from obelisk.pipelines.architectures.dory2 import Dory2Config
from obelisk.pipelines.architectures.dory2 import weight_adapters as dory2
from obelisk.pipelines.architectures.gpt_oss import GptOssConfig
from obelisk.pipelines.architectures.gpt_oss import weight_adapters as gpt_oss
from obelisk.pipelines.architectures.llama3 import Llama3Config
from obelisk.pipelines.architectures.qwen3 import Qwen3Config
from obelisk.pipelines.architectures.qwen3_5 import Qwen3_5Config
from obelisk.pipelines.architectures.qwen3_5 import weight_adapters as qwen3_5
from obelisk.pipelines.architectures.qwen3_moe import Qwen3MoeConfig
from obelisk.pipelines.architectures.qwen3_moe import weight_adapters as qwen3_moe

ARCHITECTURES = {
    config.architecture: (config, adapter)
    for config, adapter in (
        (Dory2Config, dory2),
        (GptOssConfig, gpt_oss),
        (Llama3Config, weight_adapters),
        (Qwen3Config, weight_adapters),
        (Qwen3_5Config, qwen3_5),
        (Qwen3MoeConfig, qwen3_moe),
    )
}
"""The config of each architecture, and the module that converts its checkpoints."""

DTYPES = {
    "BF16": np.dtype(np.uint16),
    "F16": np.dtype(np.float16),
    "U8": np.dtype(np.uint8),
    "U32": np.dtype(np.uint32),
}
"""What the tensors of a checkpoint are read as. Numpy has no bf16, so such a tensor is the uint16
array of its bits. Weights of 4 bits are stored as bytes. Numbers in f16 are rounded to bf16,
because models run in it."""


class SafetensorsCheckpoint(Mapping[str, np.ndarray]):
    """The tensors of a downloaded checkpoint, memory-mapped. See `DTYPES`."""

    def __init__(self, snapshot: Path) -> None:
        self._tensors: dict[str, tuple[Path, np.dtype, int, tuple[int, ...]]] = {}
        for path in sorted(snapshot.glob("*.safetensors")):
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if meta["dtype"] not in DTYPES:
                    raise RuntimeError(
                        f"{name} is {meta['dtype']}; the megakernel expects one of {list(DTYPES)}"
                    )
                start = 8 + n + meta["data_offsets"][0]
                self._tensors[name] = (
                    path,
                    DTYPES[meta["dtype"]],
                    start,
                    tuple(meta["shape"]),
                )

    def __getitem__(self, name: str) -> np.ndarray:
        path, dtype, offset, shape = self._tensors[name]
        array = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)
        return to_bf16(array) if dtype == np.float16 else array

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)


class RegroupedCheckpoint(Mapping[str, np.ndarray]):
    """A checkpoint of MLX whose scales and offsets are for groups of `group_size` weights.

    Kernels take one for every 64, so each is repeated. That changes no number, but it is more to
    read: 4.5 bits for a weight instead of 4.25 with groups of 128.
    """

    def __init__(self, arrays: Mapping[str, np.ndarray], *, group_size: int) -> None:
        self._arrays = arrays
        self._times, rest = divmod(group_size, affine4.GROUP)
        if rest:
            raise ValueError(f"cannot split groups of {group_size}")

    def __getitem__(self, name: str) -> np.ndarray:
        array = self._arrays[name]
        if name.endswith((".scales", ".biases")):
            return np.repeat(array, self._times, axis=-1)
        return array

    def __iter__(self) -> Iterator[str]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)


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
    config_class, adapter = ARCHITECTURES[manifest["architecture"]]
    modules = (weight_adapters, adapter, rope, mxfp4)
    code = [inspect.getsource(module) for module in modules]
    want = json.dumps([snapshot.name, max_seq_len, manifest["config"], code])
    if stamp.exists() and stamp.read_text() == want:
        return
    config = config_class.from_dict(manifest["config"])
    config.check_checkpoint(json.loads((snapshot / "config.json").read_text()))
    out.mkdir(parents=True, exist_ok=True)
    for stale in [stamp, *out.glob("*.npy")]:
        stale.unlink(missing_ok=True)
    checkpoint = SafetensorsCheckpoint(snapshot)
    arrays = adapter.convert_state_dict(checkpoint, config, max_seq_len=max_seq_len)
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", np.ascontiguousarray(array))
    stamp.write_text(want)
