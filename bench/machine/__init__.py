"""What runs on the laptop: reaching a GPU machine, setting it up and starting a run on it.

    remote.py               commands, detached jobs and file transfer over ssh
    runpod.py               creating and terminating pods
    components.py           what the machine needs: checked, installed and shown as a table
    compile_megakernels.py  model -> megakernels in artifacts/, in the pixi environment

`cli.py` is the entry point. This package and `harness` need only the standard library, except
compile_megakernels.py, which needs the compiler.
"""
