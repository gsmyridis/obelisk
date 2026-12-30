"""Python front end of the Obelisk megakernel compiler.

Describe a model with :mod:`obelisk.nn`, trace it into a :class:`~obelisk.graph.Graph`,
and compile the graph into one persistent GPU program, or into Metal kernels for a Mac:

.. code-block:: python

    from obelisk.graph import TensorType
    from obelisk.nn import SwiGLUBlock

    block = SwiGLUBlock(2048, 6144)
    x_type = TensorType(block.dtype, ["B", 2048], device=block.device)
    graph = block.trace(x_type)
    print(graph.emit_mojo().source)

The package has one module per concern:

- :mod:`obelisk.nn`: modules, the building blocks of models.
- :mod:`obelisk.pipelines`: published models, and how to load their checkpoints.
- :mod:`obelisk.functional`: operations on :class:`~obelisk.tensor.Tensor`.
- :mod:`obelisk.tensor`: the tensor type that modules are written against.
- :mod:`obelisk.graph`: the graph under them, its types and its operations.
- :mod:`obelisk.compiler`: compilation stages, rewrites and lowered graphs.
- :mod:`obelisk.artifact`: what the compiler emits, and how to move it between machines.
- :mod:`obelisk.engine`: builds what was emitted and runs it on the GPU.
- :mod:`obelisk.metal`: what is emitted for a Mac, and how it runs.
- :mod:`obelisk.arrays`: how buffers are held in numpy.
- :mod:`obelisk.timeline`: where the time of a run went, for graphs that record it.
- :mod:`obelisk.dtype`: element types.
- :mod:`obelisk.mxfp4`: how weights of 4 bits are handed to the engine.
- :mod:`obelisk.affine4`: the same for weights as MLX quantizes them.
- :mod:`obelisk.errors`: exceptions.

Importing any of them does not load the compiler, which is a native extension. Creating a
:class:`~obelisk.graph.Graph` does. A machine that only runs megakernels needs neither the
extension nor ``rich``.
"""
