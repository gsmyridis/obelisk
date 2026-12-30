"""Benchmarks engines on the GPU of this Mac.

    python -m mac.run --model NAME [--batches 1 4 8] [--engines obelisk mlx ...] [--rounds 3]

Every engine is started once per round, in another order each time. Its tokens are compared with
those of HuggingFace, and then it is timed on the same prompts as the others. All samples are
appended to `results/mac/<time>.jsonl`, which `mac.report` summarizes. `mac/README.md` explains the
method.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import subprocess
import sys
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness import reference_tokens, roofline
from harness.config import ServerOptions, Workload
from harness.driver_process import DriverProcess
from harness.engines.openai_server import ServerEngine

from . import machine
from .paths import BENCH, GGUF, RESULTS

CHECK_MARGIN = 0.5
"""As `check_margin` of the engines in `configs/engines.toml`."""

MIN_TOKENS = 64
"""A shorter text is not timed."""

REST = 1.5
"""The pause before each run, as a multiple of how long the run before took.

With a charger of 65 W, an M4 Max got 13% slower within 45 s of 4-bit matrix products, for which it
also drew on its battery. Without pauses, the clock of the GPU depends on what ran before.
"""

CHECKED_PROMPTS = 8
CHECKED_POSITIONS = 400
REFERENCE_FIELDS = ("prompts", "tokens", "top_logits")


@dataclass(frozen=True)
class EngineSpec:
    """An entry of `engines.toml`."""

    name: str
    kind: str
    python: str | None = None
    driver: str = ""
    arguments: list[str] = field(default_factory=list)
    command: str = ""
    env: dict[str, str] = field(default_factory=dict)
    packages: list[str] = field(default_factory=list)
    version: str = ""
    batches: list[int] | None = None
    models: list[str] | None = None
    takes_text: bool = False
    """Whether prompts have to be sent as text."""

    def runs(self, model: str, batch: int) -> bool:
        """Whether the engine can run this case at all."""
        return (self.batches is None or batch in self.batches) and (
            self.models is None or model in self.models
        )


@dataclass(frozen=True)
class Case:
    """What is timed."""

    model: str
    batch: int
    prompt_len: int
    new_tokens: int

    @property
    def max_len(self) -> int:
        """Positions of the KV cache. A power of two, as engines round it up in different ways."""
        return max(1024, 1 << (self.prompt_len + self.new_tokens).bit_length())


class Driver:
    """An engine that a program of ours runs."""

    def __init__(self, spec: EngineSpec, case: Case, log: Path) -> None:
        snapshot = roofline.find_snapshot(case.model)
        if snapshot is None or spec.python is None:
            raise RuntimeError(f"no checkpoint of {case.model}")
        command = [str(BENCH / spec.python), "-m", f"mac.drivers.{spec.driver}"]
        command += ["--model", case.model, "--snapshot", str(snapshot)]
        command += ["--batch", str(case.batch), "--max-len", str(case.max_len)]
        env = {"PYTHONPATH": f"{BENCH}:{BENCH.parent}", "HF_HUB_OFFLINE": "1"}
        self._process = _ReadyDriver([*command, *spec.arguments], log, env | spec.env)
        self.description = json.loads(self._process.description)
        self.predicts = self.description.pop("predicts", False)

    def predict(self, texts: list[list[int]]) -> list[list[int]]:
        """The most likely token after every position of each text."""
        return json.loads(self._process.ask(json.dumps({"predict": texts}), "answer"))[
            "tokens"
        ]

    def decode(self, prompts: list[list[int]], new_tokens: int) -> dict[str, Any]:
        """Tokens and times, see `drivers/protocol.py`."""
        request = json.dumps({"decode": prompts, "new_tokens": new_tokens})
        return json.loads(self._process.ask(request, "answer"))

    def stop(self) -> None:
        """Ends the process, which frees its memory."""
        self._process.stop()


class _ReadyDriver(DriverProcess):
    """Keeps what the driver says of itself when it is ready."""

    description = ""

    def __init__(self, command: list[str], log: Path, env: dict[str, str]) -> None:
        super().__init__(command, log, 900, cwd=BENCH, env=env)

    def expect(self, word: str) -> str:
        rest = super().expect(word)
        if word == "ready":
            self.description = rest
        return rest


class Server(ServerEngine):
    """An engine behind a server. The prompts are sent as token ids, if it takes them."""

    def __init__(self, spec: EngineSpec, case: Case, log: Path) -> None:
        name, loops = roofline.split_loops(case.model)
        gguf = (GGUF / f"{name.replace('/', '--')}.gguf").relative_to(BENCH)
        # The base class fills in the placeholders that all servers have.
        command = spec.command.replace("{gguf}", str(gguf))
        command = command.replace("{batch}", "{max_batch}")
        command = command.replace("{max_len}", "{max_model_len}")
        command = command.replace("{snapshot}", str(roofline.find_snapshot(case.model)))
        command = command.replace("{total_len}", str(case.max_len * case.batch))
        command = command.replace("{loops}", str(loops))
        workload = Workload(
            [case.model], [case.batch], [case.prompt_len], case.new_tokens,
            case.max_len, 0, 0, 1, 0, 600,
        )  # fmt: skip
        options = ServerOptions(command, startup_timeout_s=600)
        super().__init__(options, case.model, workload, log)
        os.environ.update({"HF_HUB_OFFLINE": "1", **spec.env})
        self.start()
        self.description = {"command": spec.command}
        self._takes_text = spec.takes_text
        try:
            self.model = self._listed_model()
        except Exception:
            self.stop()
            raise

    def _listed_model(self) -> str:
        """What the server calls the model, which is a path for some."""
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{self._base_url}/v1/models") as response:
                models = json.load(response)["data"]
            # Ollama lists all models that it ever imported, with a tag behind the name, and
            # this one only after importing it.
            names = [model["id"] for model in models]
            if not self._takes_text and names:
                return names[0]
            if f"{self.model}:latest" in names:
                return f"{self.model}:latest"
            time.sleep(1)
        raise TimeoutError("the server lists no model")

    def _requests(self, prompts: list[list[int]], new_tokens: int) -> list[dict]:
        bodies = super()._requests(prompts, new_tokens)
        if self._takes_text:
            return bodies
        return [
            {**body, "prompt": prompt}
            for body, prompt in zip(bodies, prompts, strict=True)
        ]

    def decode(self, prompts: list[list[int]], new_tokens: int) -> dict[str, Any]:
        """As `Driver.decode`. The arrivals are those of the whole batch: the last of each step."""
        traces = self.stream(prompts, new_tokens)
        if errors := [t.error for t in traces if t.error]:
            raise RuntimeError(errors[0])
        counts = [t.output_tokens or 0 for t in traces]
        # Ollama cannot be told to go on after the end of a text. Alone, a shorter text measures the
        # same, but in a batch the others would get faster.
        if min(counts) < new_tokens and (len(counts) > 1 or min(counts) < MIN_TOKENS):
            raise RuntimeError(f"asked for {new_tokens} tokens, got {counts}")
        first = max(t.arrivals_s[0] for t in traces)
        last = max(t.arrivals_s[-1] for t in traces)
        arrivals = [first, last]
        if all(len(t.arrivals_s) == n for t, n in zip(traces, counts, strict=True)):
            arrivals = [
                max(at) for at in zip(*(t.arrivals_s for t in traces), strict=True)
            ]
        return {"arrivals_s": arrivals, "gpu_s": [], "steps": max(counts)}

    def encode(self, text: str) -> list[int]:
        """The tokens of a text."""
        return self._tokenizer.encode(text, add_special_tokens=False)

    def generated_text(self, prompts: list[list[int]], new_tokens: int) -> list[str]:
        """The text that follows each prompt."""
        bodies = self._requests(prompts, new_tokens)
        with ThreadPoolExecutor(len(bodies)) as pool:
            answers = list(pool.map(self._client.complete, bodies))
        return [answer["choices"][0]["text"] for answer in answers]


def check(engine: Driver | Server, case: Case) -> dict[str, Any]:
    """Compares an engine with the reference of HuggingFace, and says what it found.

    Prompts are continued with greedy tokens, `case.batch` at a time. After its first difference a
    text says nothing more, so there is one verdict for each prompt. An engine that can be given a
    text is also asked what it predicts after each of its tokens, which says much more.
    """
    reference = _reference(case.model)
    new_tokens = reference_tokens.NEW_TOKENS
    agree, far = 0, []
    count = max(CHECKED_PROMPTS, case.batch)
    for at in range(0, count, case.batch):
        some = {k: reference[k][at : at + case.batch] for k in REFERENCE_FIELDS}
        for i, tokens in enumerate(_generate(engine, some, new_tokens)):
            alone = {k: [v[i]] for k, v in some.items()}
            try:
                reference_tokens.check_generated(alone, [tokens], CHECK_MARGIN)
                agree += 1
            except RuntimeError as error:
                far.append(str(error))
    found = {"prompts": count, "agree": agree, "differ": far}
    if isinstance(engine, Driver) and engine.predicts:
        texts = [s[:CHECKED_POSITIONS] for s in reference["sequences"][: case.batch]]
        try:
            found["predictions"] = reference_tokens.check_predictions(
                reference, engine.predict(texts), CHECK_MARGIN
            )
        except RuntimeError as error:
            found["predictions"] = {"error": str(error)}
    return found


def _generate(
    engine: Driver | Server, reference: dict, new_tokens: int
) -> list[list[int]]:
    prompts = reference["prompts"]
    if isinstance(engine, Driver):
        return engine.decode(prompts, new_tokens)["tokens"]
    # A server returns text. What is cut off within a character, or has another tokenization at
    # its end, is compared as far as it goes.
    got = [engine.encode(text) for text in engine.generated_text(prompts, new_tokens)]
    return [
        (tokens + want[len(tokens) :])[:new_tokens]
        for tokens, want in zip(got, reference["tokens"], strict=True)
    ]


@functools.cache
def _reference(model: str) -> dict[str, Any]:
    return json.loads(reference_tokens.reference_path(model).read_text())


def timed_prompts(case: Case, repetition: int) -> list[list[int]]:
    """Text of the model that no other repetition uses, so that no engine finds it in a cache.

    It is taken from the ends of the sequences, the last one first. `check` uses their beginnings.

    Raises:
        ValueError: If the reference is too short for that many repetitions.
    """
    sequences = _reference(case.model)["sequences"][::-1]
    prompts = []
    for i in range(repetition * case.batch, (repetition + 1) * case.batch):
        sequence = sequences[i % len(sequences)]
        end = len(sequence) - i // len(sequences) * case.prompt_len
        if end < case.prompt_len:
            raise ValueError(f"the reference of {case.model} is too short")
        prompts.append(sequence[end - case.prompt_len : end])
    return prompts


def run_engine(spec: EngineSpec, case: Case, runs: int, log: Path) -> dict:
    """Starts an engine and measures it. Failures are results too."""
    before = machine.wait_until_fair()
    begun = time.monotonic()
    engine: Driver | Server | None = None
    try:
        engine = (Driver if spec.kind == "driver" else Server)(spec, case, log)
        started_s = time.monotonic() - begun
        begun = time.monotonic()
        checked = check(engine, case)
        busy_s = time.monotonic() - begun
        samples = []
        # The first two warm up caches and clocks and are left out.
        for repetition in range(runs + 2):
            time.sleep(min(REST * busy_s, 10))
            begun = time.monotonic()
            prompts = timed_prompts(case, repetition)
            decoded = engine.decode(prompts, case.new_tokens)
            busy_s = time.monotonic() - begun
            if repetition >= 2:
                keep = ("arrivals_s", "gpu_s", "steps")
                samples.append({k: decoded[k] for k in keep if k in decoded})
        return {
            "engine_info": engine.description,
            "startup_s": started_s,
            "check": checked,
            "samples": samples,
            "before": before,
            "after": machine.conditions(),
        }
    except (Exception, SystemExit) as error:
        return {"error": f"{type(error).__name__}: {error}"[-3000:], "before": before}
    finally:
        if engine is not None:
            engine.stop()


def versions(spec: EngineSpec) -> dict[str, str]:
    """The installed versions of the packages that make up an engine."""
    if not spec.packages or spec.python is None:
        return {"release": spec.version} if spec.version else {}
    code = (
        "import sys; from importlib.metadata import version\n"
        "for p in sys.argv[1:]: print(p, version(p))"
    )
    command = [str(BENCH / spec.python), "-c", code, *spec.packages]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return dict(line.split() for line in out.splitlines())


def main() -> None:
    """Runs the cases that the command line names."""
    catalog = tomllib.loads((BENCH / "mac" / "engines.toml").read_text())
    engines = {name: EngineSpec(name, **table) for name, table in catalog.items()}
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[1])
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--engines", nargs="+", choices=engines, default=[*engines])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5, help="timed runs per start")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = args.out or RESULTS / f"{stamp}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    chosen = [engines[name] for name in args.engines]
    header = {
        "machine": machine.describe(),
        "versions": {spec.name: versions(spec) for spec in chosen},
        "model_info": roofline.bytes_per_step(args.model),
    }
    with out.open("a") as file:
        for batch in args.batches:
            case = Case(args.model, batch, args.prompt_len, args.new_tokens)
            able = [spec for spec in chosen if spec.runs(case.model, batch)]
            for round_ in range(args.rounds):
                turn = round_ % len(able)
                order = able[turn:] + able[:turn]
                for spec in order if round_ % 2 == 0 else reversed(order):
                    log = out.with_suffix("") / f"{spec.name}-b{batch}-r{round_}.log"
                    log.parent.mkdir(exist_ok=True)
                    result = run_engine(spec, case, args.runs, log)
                    record = {
                        **header,
                        "engine": spec.name,
                        "case": vars(case),
                        "round": round_,
                        **result,
                    }
                    file.write(json.dumps(record) + "\n")
                    file.flush()
                    print(_summary(record), flush=True)
    print(out)


def step_ms(record: dict) -> list[float]:
    """The mean time between tokens of each timed run, in ms."""
    steps = record["case"]["new_tokens"]
    return [
        (s["arrivals_s"][-1] - s["arrivals_s"][0]) / (s.get("steps", steps) - 1) * 1e3
        for s in record["samples"]
    ]


def _summary(record: dict) -> str:
    name = f"{record['engine']:14} B={record['case']['batch']} r{record['round']}"
    if "error" in record:
        return f"{name} FAILED {record['error'][-300:]}"
    check = record["check"]
    checked = f"{check['agree']}/{check['prompts']} {check.get('predictions', '')}"
    return f"{name} {statistics.median(step_ms(record)):8.3f} ms/step  {checked}"


if __name__ == "__main__":
    sys.exit(main())
