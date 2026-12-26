"""A child process that runs a kernel and answers one line per request.

A kernel that deadlocks spins forever, and only killing its process ends the wait. So kernels run
in a driver of their own (`engines/obelisk_driver.py`, `engines/mpk_driver.py`), and every wait
for an answer has a deadline.

A driver prints `ready` once it can take requests. A request is a line on its stdin, an answer a
line on its stdout that starts with an agreed word; other lines go to the log.
"""

from __future__ import annotations

import contextlib
import os
import queue
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO


class DriverProcess:
    """A running driver. Creating one waits until it is ready."""

    def __init__(
        self,
        command: list[str],
        log_path: Path,
        timeout_s: float,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.timeout_s = timeout_s
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a")
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            cwd=cwd,
            env={**os.environ, **(env or {})},
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        assert self.proc.stdout is not None
        threading.Thread(
            target=self._pump, args=(self.proc.stdout,), daemon=True
        ).start()
        self.expect("ready")

    def _pump(self, stdout: IO[str]) -> None:
        with stdout:
            for line in stdout:
                self.lines.put(line)
        self.lines.put(None)

    def expect(self, word: str) -> str:
        """Returns what follows `word` on the next line that starts with it."""
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                self.stop()
                raise TimeoutError(
                    f"no answer after {self.timeout_s:.0f}s: the megakernel hangs?"
                ) from None
            if line is None:
                self.log.flush()
                tail = "\n".join(
                    self.log_path.read_text(errors="replace").splitlines()[-40:]
                )
                raise RuntimeError(f"driver exited with {self.proc.wait()}:\n{tail}")
            head, _, rest = line.strip().partition(" ")
            if head == word:
                return rest
            self.log.write(line)

    def ask(self, line: str, word: str) -> str:
        """Sends a request and returns the answer that starts with `word`."""
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            pass  # it died; `expect` reports why
        return self.expect(word)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            # One that is stuck in the GPU driver stays: only a restart of the machine ends it.
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=30)
        assert self.proc.stdin is not None
        # Closing flushes what a dead driver did not read.
        with contextlib.suppress(BrokenPipeError):
            self.proc.stdin.close()
        self.log.close()
