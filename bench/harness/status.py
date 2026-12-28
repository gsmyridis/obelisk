"""The lines of a run that a person wants to see.

Everything that the harness prints ends up in the log. Engines, tests and libraries print a lot,
so the laptop only shows the lines that carry this mark.
"""

MARK = "» "


def status(message: str) -> None:
    """Prints a line that is shown while the run goes on."""
    print(MARK + message, flush=True)
