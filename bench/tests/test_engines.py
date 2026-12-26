"""The correctness gate: a kernel whose tokens are wrong is never timed."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import reference_tokens
from harness.driver_process import DriverProcess
from harness.engines.checked import CheckedEngine
from harness.measure import BatchTiming

# Answers every request with the tokens it was started with. "hang" never answers, "die" exits.
DRIVER = """
import sys, time
print("ready", flush=True)
for line in sys.stdin:
    if sys.argv[1] == "hang": time.sleep(60)
    if sys.argv[1] == "die": sys.exit("GPU fell off the bus")
    print("some library prints this")
    print("tokens", sys.argv[1], flush=True)
"""
REFERENCE = {
    "prompts": [[1, 2], [3, 4]],
    "tokens": [[5, 6], [7, 8]],
    "top_logits": [
        [{"5": 9.0, "9": 8.0}, {"6": 9.0, "9": 8.75}],
        [{"7": 9.0}, {"8": 9.0}],
    ],
}


class StubEngine(CheckedEngine[DriverProcess]):
    def __init__(self, tokens: str, log: Path) -> None:
        super().__init__("a/b", check_margin=0.5)
        self.tokens, self.log = tokens, log

    def launch_driver(self, batch: int) -> DriverProcess:
        return DriverProcess(
            [sys.executable, "-c", DRIVER, self.tokens], self.log, timeout_s=2
        )

    def decode(self, driver, prompts, new_tokens):
        flat = [int(t) for t in driver.ask("go", "tokens").split()]
        return [flat[i : i + new_tokens] for i in range(0, len(flat), new_tokens)]

    def generate(self, prompts, new_tokens) -> BatchTiming:
        self.decode(self.driver(len(prompts)), prompts, new_tokens)
        return BatchTiming(1.0, [2] * len(prompts))


class CorrectnessGateTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reference = tmp / "reference.json"
        reference.write_text(json.dumps(REFERENCE))
        self.enterContext(
            mock.patch.object(reference_tokens, "reference_path", lambda _: reference)
        )
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.log = tmp / "driver.log"

    def engine(self, tokens: str) -> StubEngine:
        engine = StubEngine(tokens, self.log)
        self.addCleanup(engine.stop)
        return engine

    def test_correct_tokens_open_the_gate(self) -> None:
        # The second token of sequence 0 is a near-tie, 0.25 below the best.
        for tokens in ("5 6 7 8", "5 9 7 8"):
            engine = self.engine(tokens)
            engine.prepare(2)
            engine.generate(REFERENCE["prompts"], 2)

    def test_nothing_is_timed_without_the_check(self) -> None:
        for tokens, why in (("9 6 7 8", "1.00 below"), ("5 1 7 8", "outside the top")):
            engine = self.engine(tokens)
            with self.assertRaisesRegex(RuntimeError, why):
                engine.prepare(2)
            with self.assertRaisesRegex(RuntimeError, "has passed"):
                engine.generate(REFERENCE["prompts"], 2)
        good = self.engine("5 6 7 8")
        good.prepare(2)
        with self.assertRaisesRegex(RuntimeError, "batch 1 has passed"):
            good.generate(REFERENCE["prompts"][:1], 2)

    def test_a_broken_driver_does_not_block(self) -> None:
        with self.assertRaisesRegex(TimeoutError, "no answer"):
            self.engine("hang").prepare(2)
        with self.assertRaisesRegex(RuntimeError, "fell off the bus"):
            self.engine("die").prepare(2)
