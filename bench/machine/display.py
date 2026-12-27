"""What the laptop shows: log lines, the results, and the table of components.

A log line starts with where it comes from and the time. The statuses in the table of components
change in place. Everything, also what is not shown, goes to the markdown file of `run_log`.

While something is installed, the last lines of its output are shown faintly below the table. They
disappear when the installations are over, except those of an installation that failed.

Without a terminal, for example in a pipe, nothing can change in place. Then the table is printed
once after the checks and once at the end.
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Self

from rich import box
from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from harness.report import summary_markdown
from harness.status import MARK

from . import run_log
from .result_tables import result_tables

VISIBLE_LINES = 5
"""Lines of output below the table. Enough to see progress without pushing the table away."""

LINES_AFTER_FAILURE = 20
"""Lines of output that stay on the screen when an installation fails: package managers print the
cause near the end, followed by a few lines of advice."""

WIDTH_WITHOUT_TERMINAL = 160
"""Rich assumes 80 columns there, which would break the lines that a log is searched for."""

# =======================================================================
# LOG LINES AND REPORTS
# =======================================================================


def log(message: str, source: str = "bench", *, error: bool = False) -> None:
    """Prints a message after its source and the time, which are yellow.

    Args:
        message: One or more lines. Each gets the time.
        source: Who says it: this tool, or a program whose output it passes on.
        error: Whether it goes to stderr.
    """
    console = Console(stderr=error, highlight=False)
    prefix = f"[{source} {time.strftime('%H:%M:%S')}]"
    for line in message.splitlines():
        run_log.line(f"{prefix} {line}")
        # Soft wrapping leaves long lines in one piece, so that paths and commands can be copied.
        console.print(Text.assemble((prefix, "yellow"), f" {line}"), soft_wrap=True)


class OutputLog:
    """Logs the output of another program, which arrives in arbitrary pieces.

    The time is that of the arrival. A machine is asked for new output every 15 s at most, so its
    lines can be older by that much."""

    def __init__(self, source: str, *, only_status: bool = False) -> None:
        """Args:
        source: Who prints it.
        only_status: Shows only the lines that `harness.status` marks. All are recorded.
        """
        self._source = source
        self._only_status = only_status
        self._unfinished = ""
        self._hidden: deque[str] = deque(maxlen=LINES_AFTER_FAILURE)

    def feed(self, text: str) -> None:
        """Takes the next piece and logs the lines that are complete."""
        *finished, self._unfinished = (self._unfinished + text).split("\n")
        for line in filter(None, map(visible, finished)):
            if line.startswith(MARK) or not self._only_status:
                log(line.removeprefix(MARK), self._source)
            else:
                run_log.line(f"[{self._source} {time.strftime('%H:%M:%S')}] {line}")
                self._hidden.append(line)

    def close(self, *, failed: bool = False) -> None:
        """Logs what is left. If the program failed, also shows the last lines that were hidden."""
        self.feed("\n")
        if failed and self._hidden:
            Console(highlight=False).print(Text("\n".join(self._hidden), "dim"))


def show_results(results: Sequence[dict]) -> None:
    """Shows the results of a run: as tables in a terminal, and as markdown elsewhere."""
    markdown = summary_markdown(list(results))
    run_log.section("Report")
    run_log.markdown(markdown)
    console = Console(highlight=False)
    if console.is_terminal:
        console.print(*result_tables(results), sep="\n")
    else:
        print(markdown)


# =======================================================================
# STATUS
# =======================================================================


class Status(Enum):
    """The state of a component: what the table says, and in which colour."""

    WAITING = ("waiting", "dim")
    CHECKING = ("checking", "cyan")
    READY = ("ready", "green")
    TO_INSTALL = ("to install", "yellow")
    INSTALLING = ("installing", "cyan")
    INSTALLED = ("installed", "bold green")
    FAILED = ("failed", "bold red")
    BLOCKED = ("blocked", "red")
    """Missing, and only the user can do something about it."""

    def __init__(self, label: str, style: str) -> None:
        self.label = label
        self.style = style


_RUNNING = (Status.CHECKING, Status.INSTALLING)


@dataclass
class _Row:
    name: str
    needed: str
    found: str = ""
    status: Status = Status.WAITING
    note: str = ""


# =======================================================================
# OUTPUT OF AN INSTALLATION
# =======================================================================

# Colours, cursor movements and window titles, which would act on this terminal.
_ESCAPES = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class OutputTail:
    """The last lines of a stream of output, which arrives in arbitrary pieces."""

    def __init__(self) -> None:
        # A tuple that is replaced and never changed, because another thread draws it.
        self.lines: tuple[str, ...] = ()
        self._unfinished = ""

    def feed(self, text: str) -> None:
        """Adds the next piece."""
        *finished, self._unfinished = (self._unfinished + text).split("\n")
        shown = [line for raw in finished if (line := visible(raw))]
        self.lines = (*self.lines, *shown)[-LINES_AFTER_FAILURE:]

    def last(self, count: int) -> list[str]:
        """The last `count` lines, including one that is still being written."""
        current = visible(self._unfinished)
        return [*self.lines, *([current] if current else [])][-count:]


def visible(line: str) -> str:
    """What a terminal would show of a line. A progress bar returns to the start of its line and
    writes over it, so only what follows the last return is left."""
    written = [part for part in line.split("\r") if part.strip()]
    return _CONTROL.sub("", _ESCAPES.sub("", written[-1])).rstrip() if written else ""


# =======================================================================
# DISPLAY
# =======================================================================


class SetupDisplay:
    """Shows the components of a machine while they are checked and installed. Used in a `with`
    block, and updated by the name of a component."""

    def __init__(
        self, components: Sequence[tuple[str, str]], console: Console | None = None
    ) -> None:
        """Args:
        components: Name and requirement of each, in the order of the table.
        console: Where to draw, by default stdout.
        """
        self._console = console or Console(highlight=False)
        if not self._console.is_terminal:
            self._console.width = WIDTH_WITHOUT_TERMINAL
        self._rows = {name: _Row(name, needed) for name, needed in components}
        self._spinner = Spinner("dots", style="cyan")
        self._tail: OutputTail | None = None
        self._log = OutputLog("install", only_status=True)
        self._started = 0.0
        self._failures: list[tuple[str, str, list[str]]] = []
        self._in_place = False
        self._installed = False
        self._live = Live(
            console=self._console,
            get_renderable=self._draw,
            refresh_per_second=8,
        )

    def __enter__(self) -> Self:
        if self._console.is_terminal:
            self._in_place = True
            self._live.start()
        return self

    def __exit__(self, *_: object) -> None:
        # `stop` draws once more: the whole table without the output, which is what stays.
        self._tail, self._in_place = None, False
        if self._console.is_terminal:
            self._live.stop()
        else:
            self._console.print(self._table(list(self._rows.values())))
        self._record("Components afterwards" if self._installed else "Components")
        for name, path, lines in self._failures:
            log(f"{name} failed, the whole output is in {path} on the machine")
            self._console.print(Text("\n".join(lines), "dim"))

    def update(
        self, name: str, status: Status, *, found: str | None = None, note: str = ""
    ) -> None:
        """Changes the row of a component. Without `found`, that column stays as it is."""
        row = self._rows[name]
        row.status, row.note = status, note
        if found is not None:
            row.found = found

    def checked(self) -> None:
        """Called when every check is over and installations follow."""
        self._installed = True
        self._record("Components")
        if not self._console.is_terminal:
            self._console.print(self._table(list(self._rows.values())))

    def _record(self, title: str) -> None:
        run_log.section(title)
        run_log.table(
            ["component", "needed", "found", "status"],
            [
                [r.name, r.needed, r.found or "missing", self._label(r)]
                for r in self._rows.values()
            ],
        )

    def installing(self, name: str) -> None:
        """Marks a component as being installed. Its output goes to `output`."""
        self.update(name, Status.INSTALLING)
        self._tail, self._started = OutputTail(), time.monotonic()
        run_log.section(f"Installation of {name}")
        if not self._console.is_terminal:
            log(f"install {name}")

    def output(self, text: str) -> None:
        """Takes the next piece of output of the current installation."""
        if self._tail is not None:
            self._tail.feed(text)
        self._log.feed(text)

    def failed(self, name: str, path: str, exit_status: int, *, found: str) -> None:
        """Marks the current installation as failed and keeps the end of its output,
        whose log is at `path` on the machine.

        The exit status can be 0: what was installed is then not what is needed."""
        self.update(name, Status.FAILED, found=found, note=f"exit status {exit_status}")
        lines = self._tail.last(LINES_AFTER_FAILURE) if self._tail else []
        self._failures.append((name, path, lines))

    # ── drawing ─────────────────────────────────────────────────────────────

    def _draw(self) -> RenderableType:
        tail = Text(
            "\n".join(self._tail.last(VISIBLE_LINES)) if self._tail else "",
            style="dim",
            no_wrap=True,
            overflow="ellipsis",
        )
        rows = list(self._rows.values())
        table = self._table(rows)
        if self._in_place and self._tail is not None:
            # What does not fit cannot be drawn in place, and would hide the current installation
            # at the bottom. The components that are ready are the ones not worth looking at.
            height = len(self._console.render_lines(table, pad=False))
            if height + VISIBLE_LINES + 1 > self._console.height:
                busy = [r for r in rows if r.status is not Status.READY]
                table = self._table(busy)
                table.caption = f"and {len(rows) - len(busy)} that are ready"
        return Group(table, tail) if tail.plain else table

    def _table(self, rows: Sequence[_Row]) -> Table:
        table = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
        table.add_column("component", no_wrap=True)
        table.add_column("needed", style="dim", overflow="fold")
        table.add_column("found", overflow="fold")
        table.add_column("status", min_width=len("⠋ installing 00:00"))
        for row in rows:
            found = row.found or ("" if row.status in _UNKNOWN else "missing")
            table.add_row(
                Text(row.name),
                Text(row.needed),
                Text(found, "" if row.found else "dim"),
                self._status(row),
            )
        return table

    def _label(self, row: _Row) -> str:
        label = row.status.label
        if row.status is Status.INSTALLING:
            minutes, seconds = divmod(int(time.monotonic() - self._started), 60)
            label += f" {minutes}:{seconds:02}"
        if row.note:
            label += f": {row.note}"
        return label

    def _status(self, row: _Row) -> RenderableType:
        text = Text(self._label(row), row.status.style)
        if row.status in _RUNNING and self._in_place:
            self._spinner.update(text=text)
            return self._spinner
        return text


_UNKNOWN = (Status.WAITING, Status.CHECKING)
"""Before the check is over, nobody knows whether the component is missing."""
