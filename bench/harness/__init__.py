"""The benchmark harness: everything that runs next to the GPU.

    config.py            the workloads and engines declared in configs/
    gpu.py               GPU profiles, the GPU of this machine and the memory in use on it
    run.py               one worker process per (engine, model)
    worker.py            runs in an engine's venv and times it at every batch size
    measure.py           the two timing passes, which produce raw samples
    engines/             one adapter per kind of engine
    driver_process.py    a child process that runs a kernel and answers one line per request
    reference_tokens.py  tokens from HuggingFace, and the check that an engine reproduces them
    roofline.py          the fastest possible decode step, from the bytes it must move
    results.py           the result files, including those of schema 1
    metrics.py           raw samples -> metrics, as defined in METRICS.md
    report.py            metrics -> tables
    status.py            marks the lines that the laptop shows while a run goes on

Only the engine adapters and reference_tokens.py need more than the standard library, so the
harness itself never needs an engine's dependencies.
"""
