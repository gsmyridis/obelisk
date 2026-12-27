"""The runtime of emitted megakernels.

The compiler emits one Mojo file per graph, and only code that depends on the graph. That file
imports everything else from this package.

| Package   | Runs on        | Holds                                                               |
|-----------|----------------|---------------------------------------------------------------------|
| `nvidia`  | GPU, host      | The parts of Tasks: Events, tiles, tensor memory, kernels without a |
|           |                | GEMM, Task records. Also `launch`, host code that fills the tables  |
|           |                | they read.                                                          |
| `scalar`  | GPU, host      | Elementwise functions, shared so that both round alike.             |
| `host`    | host           | Checks and converts buffers. Makes the graph a Python module.       |
| `testing` | host           | CPU references and checks of the PTX. Nothing here runs in          |
|           |                | production: only files emitted with `emit_checks=True` import it.   |

Emitted code imports from these four names and never from a file inside them, so files can be
split or moved as long as the `__init__` of their package exports the same names.
`obelisk/engine.py` builds the emitted file and drives the module that `host` makes of it.
"""
