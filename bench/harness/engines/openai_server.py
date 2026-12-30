"""An engine behind an OpenAI-compatible server (vLLM, SGLang, MAX).

One server per (engine, model), sized for the largest batch in the sweep. A batch of B is B
concurrent /v1/completions requests; the engine's continuous batcher merges them into one decode
batch. Requests are sent within microseconds of each other, so at most the first step or two run
under-full: under 0.3% of a 1024-token run.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException, HTTPResponse
from pathlib import Path

from ..config import ServerOptions, Workload
from ..measure import BatchTiming, Engine, RequestTrace
from ..roofline import split_loops

REQUEST_TIMEOUT_S = 900


# =======================================================================
# CLIENT
# =======================================================================


class CompletionClient:
    """Sends completion requests to a running server. Needs only the standard library."""

    def __init__(self, base_url: str) -> None:
        self._url = f"{base_url}/v1/completions"

    def complete(self, body: dict) -> dict:
        with self._post({**body, "stream": False}) as response:
            return json.load(response)

    def stream(self, body: dict, batch_start: float) -> RequestTrace:
        """Streams one completion. Any failure ends up in the trace, with what arrived before it."""
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        trace = RequestTrace(sent_s=time.perf_counter() - batch_start)
        try:
            with self._post(body) as response:
                self._read_stream(response, trace, batch_start)
        except (OSError, HTTPException, RuntimeError, ValueError) as error:
            trace.error = f"{type(error).__name__}: {error}"
        return trace

    def _read_stream(
        self, response: HTTPResponse, trace: RequestTrace, batch_start: float
    ) -> None:
        for arrived, data in _server_sent_events(response):
            if data == "[DONE]":
                trace.end_s = arrived - batch_start
                return
            event = json.loads(data)
            if event.get("error") or event.get("object") == "error":
                raise RuntimeError(f"the server reports {data[:500]}")
            if usage := event.get("usage"):
                trace.prompt_tokens, trace.output_tokens = (
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                )
            # An event without text is not output that a user sees: a token may be held back
            # until its UTF-8 sequence is complete, and the last event only carries `usage`.
            if any(choice.get("text") for choice in event.get("choices", ())):
                trace.arrivals_s.append(arrived - batch_start)
        raise RuntimeError("the stream ended without [DONE]")

    def _post(self, body: dict) -> HTTPResponse:
        request = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            return urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S)
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")[:2000]
            raise RuntimeError(f"HTTP {error.code} from server: {message}") from error


def _server_sent_events(response: HTTPResponse) -> Iterator[tuple[float, str]]:
    """The data of each event, with the time at which the read that completed it returned."""
    pending = b""
    # read1 returns what has arrived. Reading line by line would block for more of a full buffer.
    while chunk := response.read1(1 << 16):
        arrived = time.perf_counter()
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield arrived, line.removeprefix(b"data:").strip().decode()


# =======================================================================
# ENGINE
# =======================================================================


class ServerEngine(Engine):
    """A server that is started for one model and stopped after it."""

    def __init__(
        self, options: ServerOptions, model: str, workload: Workload, log_path: Path
    ) -> None:
        self.model = model
        self._options = options
        self._log_path = log_path
        port = _free_port()
        self._command = options.command.format(
            model=model,
            port=port,
            max_batch=max(workload.batch_sizes),
            max_model_len=workload.max_model_len,
        )
        self._base_url = f"http://127.0.0.1:{port}"
        self._client = CompletionClient(self._base_url)
        self._process: subprocess.Popen | None = None

        # Prompts arrive as token ids and servers take text, so detokenize with the model's own
        # tokenizer. Tokenizing again can shift the length by a token; the length that the engine
        # reports is recorded, so the results show what was really run.
        # `AutoTokenizer` would refuse a model whose architecture transformers does not know.
        from transformers import PreTrainedTokenizerFast

        name, _ = split_loops(model)
        self._tokenizer = PreTrainedTokenizerFast.from_pretrained(name)
        self.vocab_size = len(self._tokenizer)

    def describe(self) -> dict:
        return {"command": self._command}

    # ── lifecycle ───────────────────────────────────────────────────────────

    def start(self) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("w") as log:
            # A session of its own, so that stop() reaches the whole process tree: vLLM and
            # SGLang fork workers.
            self._process = subprocess.Popen(
                shlex.split(self._command),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        deadline = time.monotonic() + self._options.startup_timeout_s
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"server exited with {self._process.returncode}:\n{self._log_tail()}"
                )
            with (
                contextlib.suppress(OSError),
                urllib.request.urlopen(
                    f"{self._base_url}/v1/models", timeout=5
                ) as response,
            ):
                if response.status == 200:
                    return
            time.sleep(3)
        raise TimeoutError(
            f"server not ready after {self._options.startup_timeout_s}s:\n{self._log_tail()}"
        )

    def stop(self) -> None:
        if self._process is None:
            return
        for sig, wait_s in ((signal.SIGINT, 30), (signal.SIGTERM, 30)):
            if self._process.poll() is None:
                self._signal(sig)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._process.wait(timeout=wait_s)
        # Also when the server itself is gone: a worker that outlives it would keep the
        # memory of the GPU.
        self._signal(signal.SIGKILL)
        self._process.wait(timeout=10)

    def _signal(self, sig: signal.Signals) -> None:
        assert self._process is not None
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._process.pid, sig)

    def _log_tail(self) -> str:
        return "\n".join(self._log_path.read_text(errors="replace").splitlines()[-60:])

    # ── generation ──────────────────────────────────────────────────────────

    def generate(self, prompts: list[list[int]], new_tokens: int) -> BatchTiming:
        bodies = self._requests(prompts, new_tokens)
        with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
            started = time.perf_counter()
            responses = list(pool.map(self._client.complete, bodies))
            elapsed = time.perf_counter() - started
        for response in responses:
            got = response["usage"]["completion_tokens"]
            if got != new_tokens:
                raise RuntimeError(
                    f"asked for {new_tokens} tokens, engine generated {got}: it ignored "
                    "min_tokens/ignore_eos. Fix the engine's command or request_extra."
                )
        return BatchTiming(elapsed, [r["usage"]["prompt_tokens"] for r in responses])

    def stream(self, prompts: list[list[int]], new_tokens: int) -> list[RequestTrace]:
        bodies = self._requests(prompts, new_tokens)
        with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
            started = time.perf_counter()
            return list(
                pool.map(lambda body: self._client.stream(body, started), bodies)
            )

    def _requests(self, prompts: list[list[int]], new_tokens: int) -> list[dict]:
        return [
            {
                "model": self.model,
                "prompt": self._to_text(prompt),
                "max_tokens": new_tokens,
                "min_tokens": new_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
                **self._options.request_extra,
            }
            for prompt in prompts
        ]

    def _to_text(self, ids: list[int]) -> str:
        text = self._tokenizer.decode(ids)
        ids = self._tokenizer.encode(text, add_special_tokens=False)[: len(ids)]
        return self._tokenizer.decode(ids)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
