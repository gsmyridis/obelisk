"""A child process that answers over stdout, one line per answer."""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO


class LineProcess:
    """Every wait has a deadline: a kernel that deadlocks spins forever."""

    def __init__(self, command: list[str], log_path: Path, timeout_s: float, *,
                 cwd: Path | None = None, env: Mapping[str, str] | None = None):
        self.timeout_s = timeout_s
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a")
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
            cwd=cwd, env={**os.environ, **(env or {})},
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        assert self.proc.stdout is not None
        threading.Thread(target=self._pump, args=(self.proc.stdout,), daemon=True).start()
        self.expect("ready")

    def _pump(self, stdout: IO[str]) -> None:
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
                raise TimeoutError(f"no answer after {self.timeout_s:.0f}s: the megakernel hangs?") from None
            if line is None:
                self.log.flush()
                tail = "\n".join(self.log_path.read_text(errors="replace").splitlines()[-40:])
                raise RuntimeError(f"driver exited with {self.proc.wait()}:\n{tail}")
            head, _, rest = line.strip().partition(" ")
            if head == word:
                return rest
            self.log.write(line)

    def ask(self, line: str, word: str) -> str:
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
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass  # stuck in the GPU driver; it goes away with the pod
        self.log.close()
