"""Runs emitted Mojo on this machine, whatever its GPU.

The source has to be emitted with ``emit_checks=True``. It then has a CPU reference, which
shares the elementwise math, the init step and the wiring of the graph with the megakernel but
none of its tiling and synchronisation, and an audit of the kernels' PTX.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from obelisk.artifact import RUNTIME_DIR, BufferRole, BufferSpec, EmittedMojo
from obelisk.dtype import DType
from obelisk.tests.reference import from_bf16

MOJO = shutil.which("mojo")

PTXAS = os.environ.get("OBELISK_PTXAS")
"""The assembler of CUDA, or a script that runs it. Only Linux and Windows have one, so on a Mac
this is a script around a container. Without it, what the assembler reports is not checked."""

TESTS_DIR = Path(__file__).resolve().parent

type Arrays = Mapping[str, np.ndarray]


def run_mojo(program: Path, env: Mapping[str, str] | None = None) -> str:
    """Runs a Mojo program in its own directory and returns what it prints."""
    assert MOJO is not None
    done = subprocess.run(
        [MOJO, "run", "-I", str(RUNTIME_DIR), "-I", str(TESTS_DIR), program.name],
        cwd=program.parent,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **(env or {})},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def audit_ptx(
    emitted: EmittedMojo, directory: Path, *, registers_fit: bool = True
) -> None:
    """Compiles every kernel to the PTX of its target and checks what it consists of.

    `runtime/testing/ptx.mojo` has the checks, such as that no accumulator is spilled. With
    `OBELISK_PTXAS`, the kernels are assembled too.

    Args:
        emitted: The graph with its kernels.
        directory: Where to write the program and the PTX.
        registers_fit: Whether every warpgroup needs at most the registers that it asks for.
    """
    name = emitted.graph_name
    program = emitted.save(directory) / "audit.mojo"
    program.write_text(
        f"from {name} import audit_{name}\n\n\ndef main() raises:\n    audit_{name}()\n",
        encoding="utf-8",
    )
    ptx_dir = directory / "ptx"
    if PTXAS:
        # Several targets of one test share the directory.
        shutil.rmtree(ptx_dir, ignore_errors=True)
        ptx_dir.mkdir()
    printed = run_mojo(program, {"OBELISK_PTX_DIR": str(ptx_dir)} if PTXAS else None)
    assert f"PTX Audit: {name}_megakernel" in printed, printed
    if PTXAS:
        check_assembly(ptx_dir, registers_fit=registers_fit)


def check_assembly(ptx_dir: Path, *, registers_fit: bool) -> None:
    """Assembles PTX and checks what only the assembler knows, because it allocates registers.

    A spill makes a kernel slow. So does an ignored `setmaxnreg`, with which a warpgroup asks for
    another number of registers than the kernel was launched with.
    """

    def assemble(ptx: Path) -> str:
        assert PTXAS is not None
        arch = ptx.suffixes[0].removeprefix(".")
        done = subprocess.run(
            [PTXAS, f"-arch={arch}", "-v", ptx.name, "-o", "/dev/null"],
            cwd=ptx_dir,
            capture_output=True,
            text=True,
            timeout=120,
        )
        report = f"{ptx.name}:\n{done.stdout}{done.stderr}"
        assert done.returncode == 0, report
        return report

    with ThreadPoolExecutor(4) as pool:
        reports = list(pool.map(assemble, sorted(ptx_dir.glob("*.ptx"))))
    assert reports, "no kernel was written"
    for report in reports:
        assert "0 bytes spill stores, 0 bytes spill loads" in report, report
    ignored = [r for r in reports if re.search("'setmaxnreg' ignored", r)]
    assert bool(ignored) != registers_fit, "\n".join(ignored or reports)


def run_reference(
    emitted: EmittedMojo,
    directory: Path,
    weights: Arrays,
    steps: Sequence[Arrays],
    dim_sizes: Mapping[str, int],
) -> list[np.ndarray]:
    """Runs the init step once and then the CPU reference once per step.

    Args:
        emitted: A graph with one output.
        directory: Where to write the program and its data.
        weights: The array of each weight, held as the engine takes it.
        steps: The array of each input, for each step. State is kept from one to the next.
        dim_sizes: The size of each symbolic dimension.

    Returns:
        The output of each step.
    """
    name = emitted.graph_name
    emitted.save(directory)
    # The emitted functions take every buffer as a list of float32.
    setup: list[str] = []
    each_step: list[str] = []
    arguments: list[str] = []
    (output,) = (spec for spec in emitted.buffers if spec.role is BufferRole.OUTPUT)

    def write(file: str, spec: BufferSpec, array: np.ndarray) -> None:
        if spec.dtype is DType.uint32:
            # Words with 4-bit weights, which the reference takes bit by bit.
            values = array.view(np.float32)
        else:
            values = from_bf16(array) if spec.dtype is DType.bfloat16 else array
        values.astype(np.float32, copy=False).tofile(directory / file)

    for i, spec in enumerate(emitted.init_buffers):
        write(f"param_{i}", spec, weights[spec.name])
    if emitted.init_buffers:
        params = (f'read_f32("param_{i}")' for i in range(len(emitted.init_buffers)))
        setup.append(f"var derived = {name}_init_host({', '.join(params)})")

    for i, spec in enumerate(emitted.buffers):
        argument = f"buf_{i}"
        match spec.role:
            case BufferRole.INPUT:
                for step, inputs in enumerate(steps):
                    write(f"{argument}_{step}", spec, inputs[spec.name])
                each_step.append(
                    f'var {argument} = read_f32(String(t"{argument}_{{step}}"))'
                )
            case BufferRole.WEIGHT:
                write(argument, spec, weights[spec.name])
                setup.append(f'var {argument} = read_f32("{argument}")')
            case BufferRole.STATE:
                size = " * ".join(map(str, spec.shape))
                setup.append(f"var {argument} = List[Float32](length={size}, fill=0.0)")
            case BufferRole.DERIVED:
                # Named after the result of the init step that it holds.
                argument = f"derived[{spec.name.rpartition('_')[2]}]"
            case BufferRole.OUTPUT:
                setup.append("var output = List[Float32]()")
                argument = "output"
        arguments.append(argument)
    arguments += (str(dim_sizes[dim]) for dim in emitted.symbolic_dims)
    each_step.append(f"reference_{name}({', '.join(arguments)})")
    each_step.append('write_f32(String(t"out_{step}"), output)')

    program = directory / "run_reference.mojo"
    lines = [
        "from f32_files import read_f32, write_f32",
        f"from {name} import *",
        "",
        "",
        "def main() raises:",
        *(f"    {line}" for line in setup),
        f"    for step in range({len(steps)}):",
        *(f"        {line}" for line in each_step),
    ]
    program.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_mojo(program)
    shape = [d if isinstance(d, int) else dim_sizes[d] for d in output.shape]
    return [
        np.fromfile(directory / f"out_{step}", np.float32).reshape(shape)
        for step in range(len(steps))
    ]
