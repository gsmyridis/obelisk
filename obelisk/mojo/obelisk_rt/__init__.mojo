"""The runtime of emitted megakernels.

- `hopper`: what kernels for NVIDIA Hopper (`sm_90a`) are made of.
- `scalar`: elementwise functions that kernels and host code share.
- `host`: owns the buffers of a graph, launches it, and makes it a Python module.
- `testing`: CPU references and PTX checks. Nothing here runs in production.
"""
