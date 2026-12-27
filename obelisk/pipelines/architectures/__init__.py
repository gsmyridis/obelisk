"""One package per model architecture.

Each has the same modules, so that a new architecture can be read like the others:

- ``model_config``: the hyperparameters.
- a module named after the architecture: the model.

:mod:`.decoder_common` has what they share, including the conversion of HuggingFace
checkpoints. All of it can be imported without the compiler. Only tracing a model needs it.
"""
