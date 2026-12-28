"""Which value of a comparison is called the best."""

import unittest
from typing import Any
from unittest import mock

from machine.result_tables import Measure, compared


def _cells(
    values: list[float | None],
    lower_is_better: bool | None,
    prompt_processing: tuple[str, ...] = ("prefill",) * 3,
) -> list[tuple[str, bool]]:
    """The text of each cell, and whether it is shown as the best."""
    results: list[Any] = [
        {"error": None, "engine": {"prompt_processing": p}} for p in prompt_processing
    ]
    metrics: list[Any] = [mock.Mock(x=v, tokens_per_arrival=1.0) for v in values]
    measure = Measure("x", lambda m: m.x, 1, lower_is_better, "prefill")  # type: ignore[attr-defined]
    cells = compared(measure, results, metrics)
    return [(c.plain, c.style == "bold green") for c in cells]


class ComparedTests(unittest.TestCase):
    def test_distance_from_the_best(self) -> None:
        self.assertEqual(
            _cells([2.0, 3.0, None], True),
            [("2.0", True), ("3.0 +50.0%", False), ("—", False)],
        )
        self.assertEqual(
            _cells([2.0, 3.0, 4.0], False),
            [("2.0 -50.0%", False), ("3.0 -25.0%", False), ("4.0", True)],
        )

    def test_what_is_not_comparable_cannot_win(self) -> None:
        """Obelisk has no prefill, so its short first token must not beat the others."""
        cells = _cells([1.0, 3.0, 4.0], True, ("token_by_token", "prefill", "prefill"))
        self.assertEqual(
            cells, [("1.0 *", False), ("3.0", True), ("4.0 +33.3%", False)]
        )


if __name__ == "__main__":
    unittest.main()
