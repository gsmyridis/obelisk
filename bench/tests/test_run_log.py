"""The markdown log of a command that fails."""

import tempfile
import unittest
from pathlib import Path

from machine import run_log


class RecordingTests(unittest.TestCase):
    def test_a_crash_is_recorded(self) -> None:
        """The log matters most then. Output that was being written must be closed as a code
        block, or the error after it would be read as output."""
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "log.md"
        with self.assertRaises(ValueError), run_log.recording(path, "t"):
            run_log.line("last output")
            raise ValueError("the cause")
        text = path.read_text()
        before, after = text.split("## Stopped")
        self.assertTrue(before.rstrip().endswith(f"last output\n{run_log.FENCE}"))
        self.assertIn("`ValueError`: the cause", after)
        self.assertEqual(text.count(run_log.FENCE) % 2, 0)

    def test_the_end_of_a_long_file_is_kept(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = directory / "server.log"
        source.write_text("start\n" + "x\n" * 200_000 + "the cause\n")
        with run_log.recording(directory / "log.md", "t"):
            run_log.file(source)
        text = (directory / "log.md").read_text()
        self.assertLess(len(text), 250_000)
        self.assertIn("start", text)
        self.assertIn("the cause", text)
        self.assertIn("left out", text)


if __name__ == "__main__":
    unittest.main()
