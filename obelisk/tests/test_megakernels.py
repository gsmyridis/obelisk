"""Runs megakernels on an NVIDIA H100, H200 or B200 and compares them with their definition:

    python -m unittest -v obelisk.tests.test_megakernels

Skipped on any other machine. On a machine without the compiler, set ``OBELISK_ARTIFACTS`` to
what ``python -m obelisk.tests.test_megakernels --emit DIR [TARGET]`` wrote on one that has it.

Each graph runs both as a megakernel and as separate kernels. If only the megakernel is
wrong, look at its events; if both are, look at the tiles.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import unittest
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np

from obelisk.artifact import EmittedMojo
from obelisk.engine import InferenceSession, Model
from obelisk.nn import rope_tables
from obelisk.tests import graphs, reference
from obelisk.tests.graphs import BATCH, MAX_SEQ_LEN, QWEN3, Arrays, trace

GRAPHS = (
    "mlp",
    "biased_mlp",
    "swiglu",
    "qwen3",
    "llama3",
    "gpt_oss",
    "gpt_oss_many_rows",
    "gpt_oss_long",
    "qwen3_long",
    "qwen3_profile",
)


TARGETS = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}
"""The target for each GPU, by a part of its name."""


def target_of_this_machine() -> str | None:
    """The target whose megakernels run on this machine's GPU, if there is one."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    command = [smi, "--query-gpu=name", "--format=csv,noheader"]
    names = subprocess.run(command, capture_output=True, text=True).stdout
    return next((target for gpu, target in TARGETS.items() if gpu in names), None)


def emit(name: str, target: str | None = None) -> EmittedMojo:
    """Compiles one of ``GRAPHS``, or loads it if ``OBELISK_ARTIFACTS`` is set.

    Args:
        name: The graph.
        target: The value of a ``Target``. Defaults to the one of this machine, or Hopper.
    """
    if artifacts := os.environ.get("OBELISK_ARTIFACTS"):
        return EmittedMojo.load(Path(artifacts) / name)
    # The compiler, which machines that only load artifacts do not have.
    from obelisk.compiler import Target

    chosen = Target(target or target_of_this_machine() or Target.HOPPER)
    return trace(name).emit_mojo(target=chosen, profile=name == "qwen3_profile")


@unittest.skipUnless(target_of_this_machine(), "needs an NVIDIA H100, H200 or B200")
class MegakernelTests(graphs.GraphChecks[EmittedMojo]):
    def setUp(self) -> None:
        super().setUp()
        self.session = InferenceSession()

    def emit(self, name: str) -> EmittedMojo:
        return emit(name)

    def load(
        self, emitted: EmittedMojo, weights: Arrays, dim_sizes: Mapping[str, int]
    ) -> Iterator[tuple[str, Model]]:
        compiled = self.session.compile(emitted)
        for mode, separate in (("separate kernels", True), ("megakernel", False)):
            model = self.session.init(
                compiled,
                weights_registry=weights,
                dim_sizes=dim_sizes,
                separate_kernels=separate,
            )
            # The PTX audit cannot see this: the driver allocates registers after it. Separate
            # kernels are left out, because products with a bias and 4 rows of these small sizes
            # spill 8 bytes on Blackwell. Those of real models do not (`docs/Improvements.md`).
            if not separate:
                for kernel in model.kernels():
                    with self.subTest(kernel=kernel):
                        self.assertEqual(kernel.spilled_bytes, 0)
            yield mode, model

    def test_profile(self) -> None:
        """Catches recording that changes the result, a role that writes to the record of
        another task, records that are not cleared between runs, and clocks of the SMs that
        are not aligned."""
        plain, profiled = emit("qwen3"), emit("qwen3_profile")
        cos, sin = rope_tables(MAX_SEQ_LEN, QWEN3.head_dim, QWEN3.rope_theta)
        fixed = {
            **reference.random_weights(plain, self.rng),
            "cos": cos,
            "sin": sin,
        }
        args = (np.arange(BATCH, dtype=np.int32), np.zeros(BATCH, np.int32))
        models = [
            self.session.init(self.session.compile(emitted), weights_registry=fixed)
            for emitted in (plain, profiled)
        ]
        (expected,), (logits,) = (model.execute(*args) for model in models)
        np.testing.assert_array_equal(logits, expected)
        models[1].execute(*args)
        timeline = models[1].timeline()

        print(timeline.summary())
        for phase in np.unique(timeline.family * 2 + timeline.is_merge):
            mine = timeline.family * 2 + timeline.is_merge == phase
            tasks = np.sort(timeline.task[mine])
            np.testing.assert_array_equal(tasks, np.arange(len(tasks)))
        self.assertEqual(set(timeline.family), set(range(profiled.num_task_families)))
        for activity, time in timeline.activities().items():
            with self.subTest(activity):
                self.assertGreaterEqual(time.min(), -1.0)
        # Not tuned: one step of the coarsest shared timer that is reported for an H100. The
        # summary printed above has the measured value.
        self.assertLess(timeline.clock_error(), 1000)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--emit"]:
        for graph in GRAPHS:
            emit(graph, *sys.argv[3:4]).save(Path(sys.argv[2]) / graph)
    else:
        unittest.main()
