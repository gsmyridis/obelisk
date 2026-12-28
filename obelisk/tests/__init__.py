"""Tests of the front end, of emitted megakernels and of what runs them.

- ``test_frontend``: graphs, modules and the compiler behind them.
- ``test_architectures``: the Qwen3 and Llama 3 models and their checkpoint conversion.
- ``test_emitted_mojo``: emitted source, on any machine with Mojo.
- ``test_engine``: the engine and the Mojo runtime, on the GPU of this machine.
- ``test_megakernels``: whole megakernels, on an H100, H200 or B200.

Run all with ``pixi run python -m unittest discover -s obelisk/tests -t .``. Tests that need
something this machine lacks are skipped.
"""
