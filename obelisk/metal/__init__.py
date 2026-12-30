"""Graphs on Apple GPUs.

The compiler emits Metal source and a list of dispatches
(:class:`~obelisk.metal.artifact.EmittedMetal`), and
:class:`~obelisk.metal.model.MetalModel` runs them.
:class:`~obelisk.engine.InferenceSession` creates both, so most programs do not need this package.

- :mod:`obelisk.metal.artifact`: what the compiler emits.
- :mod:`obelisk.metal.device`: calls ``runtime.m``, the host side in Objective-C.
- :mod:`obelisk.metal.storage`: stores weights in the order in which kernels read them.
- :mod:`obelisk.metal.model`: loads weights and runs graphs.
- ``runtime/``: Metal source that every graph uses.
"""
