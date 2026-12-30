"""lithos-metal without a draft model.

    python -m mac.drivers.lithos --model NAME --snapshot DIR --batch 1 --max-len N

The prompt is decoded token by token. Generation runs as in its own `generate`: 8 steps in a command
buffer, 3 of those in flight. It returns when all tokens are done, so only the first and
the last arrival are known.
"""

from __future__ import annotations

import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from monolith.generate import load_session

from ..paths import ENVS
from .protocol import Decoded, arguments, serve

STEPS_PER_COMMAND_BUFFER = 8
PACKED_CONTEXT = 4096
"""Its default, and what the program is compiled for."""


class LithosDecoder:
    """The decode program of a lithos session, whose weights are packed once."""

    def __init__(self, model: str, snapshot: Path) -> None:
        pack = ENVS / "lithos-packs" / model.replace("/", "--")
        if not (pack / "manifest.json").exists():
            tool = ENVS / "dl" / "lithos" / "tools" / "pack_weights.py"
            command = [sys.executable, tool, "--model", snapshot, "--out", pack]
            command += ["--max-context", str(PACKED_CONTEXT)]
            subprocess.run([*map(str, command)], check=True, stdout=sys.stderr)
        self._session = load_session(str(snapshot), str(pack), eos=-1, autotune=True)
        self._engine = self._session.engine(1)
        self._state = self._engine.buffers[self._engine.program.step_state]

    def describe(self) -> dict[str, Any]:
        return {"version": version("lithos-metal"), "prompt": "token_by_token"}

    def _feed(self, token: int) -> None:
        layout = self._session.layout
        state = layout.unpack(self._state.read(0, layout.size))
        state.update(pending_tokens=[token], t_this_step=1, stop_at=0)
        self._state.write(layout.pack(state), 0)

    def decode(self, prompts: list[list[int]], new_tokens: int) -> Decoded:
        (prompt,) = prompts
        started = time.perf_counter()
        self._session.reset()
        for token in prompt:
            self._feed(token)
            result = self._engine.run(1, steps_per_cb=1, in_flight=1)
        tokens = list(result.tokens)
        arrivals = [time.perf_counter() - started]
        left = new_tokens - 1
        if left:
            result = self._engine.run(
                left, steps_per_cb=STEPS_PER_COMMAND_BUFFER, in_flight=3
            )
            arrivals.append(time.perf_counter() - started)
            tokens += result.tokens
        return Decoded([tokens], arrivals)


if __name__ == "__main__":
    args = arguments().parse_args()
    serve(LithosDecoder(args.model, args.snapshot))
