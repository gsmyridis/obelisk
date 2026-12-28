import contextlib
import io
import unittest

from rich.console import Console

from machine.display import OutputLog, OutputTail, SetupDisplay, Status


class OutputTailTests(unittest.TestCase):
    def test_pieces_of_a_line(self) -> None:
        """The log is read at arbitrary moments, so a line can arrive in parts."""
        tail = OutputTail()
        tail.feed("Resol")
        self.assertEqual(tail.last(5), ["Resol"])
        tail.feed("ved 3 packages\n\nDown")
        self.assertEqual(tail.last(5), ["Resolved 3 packages", "Down"])

    def test_what_would_break_the_table(self) -> None:
        """Progress bars and escape sequences move the cursor, on which the table relies."""
        tail = OutputTail()
        tail.feed("10%\r 50%\r\x1b[2K\x1b[32m 90%\x1b[0m\r\n\x1b[1Adone\x07")
        self.assertEqual(tail.last(5), [" 90%", "done"])


class LogTests(unittest.TestCase):
    def test_every_line_of_a_program_has_the_time(self) -> None:
        """Also a line that arrives in parts, and the last one without a line break."""
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            output = OutputLog("run")
            for piece in ("fir", "st\nsecond ", "[bold]line[/bold]\n\nlast"):
                output.feed(piece)
            output.close()
        self.assertRegex(
            shown.getvalue(),
            r"^\[run [\d:]{8}\] first\n\[run [\d:]{8}\] second \[bold\]line\[/bold\]\n"
            r"\[run [\d:]{8}\] last\n$",
        )


class SetupDisplayTests(unittest.TestCase):
    def test_low_terminal_keeps_the_current_installation_visible(self) -> None:
        """What does not fit is cut off at the bottom, which is where the venvs are."""
        screen = Console(file=io.StringIO(), force_terminal=True, width=80, height=14)
        names = [f"component-{i}" for i in range(15)]
        with SetupDisplay([(name, "any") for name in names], screen) as display:
            for name in names[:-1]:
                display.update(name, Status.READY, found="1")
            display.installing(names[-1])
            display.output("downloading\n")
            frame = screen.render_lines(display._draw(), pad=False)
        text = "\n".join("".join(s.text for s in line) for line in frame)
        self.assertLessEqual(len(frame), 14)
        self.assertIn("component-14", text)
        self.assertIn("downloading", text)
