"""Drive an engine through its OpenAI-compatible server (vLLM, SGLang, MAX).

One server per (backend, model), sized for the largest batch in the sweep. A batch of B
is B concurrent non-streaming /v1/completions requests; the engine's continuous batcher
merges them into one decode batch. Requests are sent within microseconds of each other,
so at most the first step or two run under-full — under 0.3% of a 1024-token run.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..protocol import GenResult


class OpenAIServer:
    def __init__(
        self,
        *,
        command: str,
        model: str,
        max_batch: int,
        max_model_len: int,
        log_path: Path,
        request_extra: dict[str, Any],
        startup_timeout_s: int,
    ):
        self.model = model
        self.port = _free_port()
        self.command = command.format(
            model=model, port=self.port, max_batch=max_batch, max_model_len=max_model_len
        )
        self.log_path = log_path
        self.request_extra = request_extra
        self.startup_timeout_s = startup_timeout_s
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None

        # Prompts arrive as token ids; servers take text, so detokenize with the model's
        # own tokenizer. Re-tokenization can shift the length by a token; the engine's
        # reported prompt_tokens is recorded so the report shows what was really run.
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.vocab_size = len(self.tokenizer)

    def describe(self) -> dict:
        return {"command": self.command}

    # ── lifecycle ───────────────────────────────────────────────────────────
    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("w")
        # New session so stop() can kill the engine's whole process tree (vLLM/SGLang fork workers).
        self.proc = subprocess.Popen(
            shlex.split(self.command), stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, env=os.environ.copy(),
        )
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}:\n{self._log_tail()}")
            try:
                with urllib.request.urlopen(f"{self.base}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(3)
        raise TimeoutError(f"server not ready after {self.startup_timeout_s}s:\n{self._log_tail()}")

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        for sig, wait_s in ((signal.SIGINT, 30), (signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                return
            try:
                self.proc.wait(timeout=wait_s)
                return
            except subprocess.TimeoutExpired:
                continue

    # ── generation ──────────────────────────────────────────────────────────
    def generate(self, prompts: list[list[int]], new_tokens: int) -> GenResult:
        bodies = [
            {
                "model": self.model,
                "prompt": self._to_text(p),
                "max_tokens": new_tokens,
                "min_tokens": new_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
                "stream": False,
                **self.request_extra,
            }
            for p in prompts
        ]
        with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
            t0 = time.perf_counter()
            responses = list(pool.map(self._post, bodies))
            elapsed = time.perf_counter() - t0

        for r in responses:
            got = r["usage"]["completion_tokens"]
            if got != new_tokens:
                raise RuntimeError(
                    f"asked for {new_tokens} tokens, engine generated {got}: it ignored "
                    "min_tokens/ignore_eos. Fix the backend's command or request_extra."
                )
        return GenResult(elapsed, [r["usage"]["prompt_tokens"] for r in responses])

    def _to_text(self, ids: list[int]) -> str:
        text = self.tokenizer.decode(ids)
        ids = self.tokenizer.encode(text, add_special_tokens=False)[: len(ids)]
        return self.tokenizer.decode(ids)

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} from server: {e.read().decode(errors='replace')[:2000]}") from e

    def _log_tail(self, n: int = 60) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "(no log)"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
