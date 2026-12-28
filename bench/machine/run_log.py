"""The full record of a command, as one markdown file.

The screen shows what a person needs at a glance. This file has the rest, for finding out what went
wrong and for agents: every log line, all output of compilers, installations and engines, the
component tables and the report.

It is written as things happen, so it is complete up to the end of a command that crashed.
"""

from __future__ import annotations

import traceback
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

FENCE = "`" * 8
"""Longer than any fence that the recorded output may contain itself."""

HEAD_BYTES, TAIL_BYTES = 50_000, 150_000
"""What is copied of a log file that is longer than both together. A server that logs every request
can write 20 MB, and its start and its end are what explains a failure."""

# The log of the command that runs, if it keeps one. It is global because a line can come from
# anywhere, down to the retries of a request to RunPod.
_file: TextIO | None = None
_in_fence = False


@contextmanager
def recording(path: Path, title: str) -> Iterator[None]:
    """Records everything in the block to a new file. An exception is recorded too."""
    global _file, _in_fence
    path.parent.mkdir(parents=True, exist_ok=True)
    # Line by line, so that a crash loses nothing.
    with path.open("w", buffering=1, encoding="utf-8") as _file:
        _in_fence = False
        try:
            markdown(f"# {title}")
            yield
        except BaseException as error:
            section("Stopped")
            markdown(f"`{type(error).__name__}`: {error}")
            if not isinstance(error, SystemExit):
                for text in traceback.format_exception(error):
                    line(text.rstrip("\n"))
            raise
        finally:
            _end_fence()
            _file = None


def section(title: str, level: int = 2) -> None:
    """Starts a section."""
    markdown(f"{'#' * level} {title}")


def markdown(text: str) -> None:
    """Records markdown as it is."""
    _end_fence()
    if _file is not None:
        _file.write(f"{text}\n\n")


def line(text: str) -> None:
    """Records output. Consecutive lines share a code block."""
    global _in_fence
    if _file is None:
        return
    if not _in_fence:
        _file.write(f"{FENCE}text\n")
        _in_fence = True
    _file.write(f"{text}\n")


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """Records a table."""
    lines = [header, ["---"] * len(header), *rows]
    markdown("\n".join(f"| {' | '.join(cells)} |" for cells in lines))


def file(path: Path) -> None:
    """Records the content of a log file, shortened in the middle if it is very long."""
    data = path.read_bytes()
    if len(data) > HEAD_BYTES + TAIL_BYTES:
        left_out = len(data) - HEAD_BYTES - TAIL_BYTES
        note = f"\n\n[{left_out} bytes are left out here, see {path}]\n\n"
        data = data[:HEAD_BYTES] + note.encode() + data[-TAIL_BYTES:]
    for text in data.decode(errors="replace").splitlines():
        line(text)


def _end_fence() -> None:
    global _in_fence
    if _in_fence and _file is not None:
        _file.write(f"{FENCE}\n\n")
    _in_fence = False
