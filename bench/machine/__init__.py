"""What runs on the laptop: reaching a GPU machine, setting it up and starting a run on it.

    remote.py               commands, detached jobs and file transfer over ssh
    runpod.py               creating and terminating pods
    components.py           what the machine needs: checked, installed and shown as a table
    stored_references.py    reference tokens that the laptop keeps for the next machine
    display.py              what the screen shows: log lines, the table of components, the results
    result_tables.py        the results as coloured tables, with the best value marked
    run_log.py              the full record of a command, as markdown
    compile_megakernels.py  model -> megakernels in artifacts/, in the pixi environment

`cli.py` is the entry point. `harness` needs only the standard library. This package also needs
rich, and compile_megakernels.py needs the compiler.
"""
