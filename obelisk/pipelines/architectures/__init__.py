"""One package per model architecture.

Each has the same modules, so that a second architecture can be read like the first:

- ``model_config``: the hyperparameters.
- a module named after the architecture: the model, built from :mod:`obelisk.nn`.
- ``weight_adapters``: turns a HuggingFace checkpoint into the inputs of the model's graph.

All of them can be imported without the compiler. Only tracing a model needs it.
"""
