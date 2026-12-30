"""What the driver gives a megakernel in each step, without a megakernel."""

import unittest

import numpy as np

from harness.engines.obelisk_driver import AlignedSequences, greedy_decode, predict


class Counter:
    """A "model" whose next token is the sum of the tokens that a sequence has read so far. Like a
    KV cache, it keeps one entry per position, so a wrong position changes the sums."""

    def __init__(self, batch: int) -> None:
        self.cache = np.full((batch, 100), 1000, np.int32)

    def execute(self, tokens: np.ndarray, positions: np.ndarray) -> list[np.ndarray]:
        for row, (token, pos) in enumerate(zip(tokens, positions, strict=True)):
            self.cache[row, pos] = token
        rows = zip(self.cache, positions, strict=True)
        return [np.array([row[: pos + 1].sum() for row, pos in rows], np.int32)]

    def start(self, tokens: np.ndarray, positions: np.ndarray) -> "Counter":
        self.outputs = self.execute(tokens, positions)
        return self

    def wait(self) -> list[np.ndarray]:
        return self.outputs


class MixedLengthsTests(unittest.TestCase):
    SEQUENCES = ([1, 2, 3, 4], [5], [6, 7])

    def test_each_sequence_is_decoded_as_if_it_were_alone(self) -> None:
        together = AlignedSequences.of([np.array(s) for s in self.SEQUENCES])
        predicted = predict(Counter(3), together)
        generated, done_at = greedy_decode(Counter(3), together, 3)
        self.assertEqual(len(done_at), 3)
        for i, sequence in enumerate(self.SEQUENCES):
            alone = AlignedSequences.of([np.array(sequence)])
            self.assertEqual(predicted[i].tolist(), np.cumsum(sequence).tolist())
            of_one, _ = greedy_decode(Counter(1), alone, 3)
            self.assertEqual(generated[i].tolist(), of_one[0].tolist())
