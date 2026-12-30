"""Draws the bar graphs of the README from docs/benchmarking/decode.toml.

    uv run --no-project --python 3.12 python bench/plot_results.py

Writes one SVG per GPU and color scheme to docs/assets/. GitHub shows the one that fits the
reader's theme.
"""

import math
import tomllib
from html import escape
from pathlib import Path
from typing import Any, NamedTuple

DOCS = Path(__file__).resolve().parent.parent / "docs"

WIDTH = 880
LABEL_WIDTH = 96  # the names of the engines
PANEL_WIDTH = (WIDTH - LABEL_WIDTH) / 3
VALUE_WIDTH = 48  # room for the number behind the longest bar
ROW = 22
BAR = 14
HEADER = 66  # name of the model, batch sizes and names of the limits
MODEL_GAP = 22


class Theme(NamedTuple):
    """The colors of one color scheme."""

    text: str
    muted: str
    axis: str
    obelisk: str
    others: str


THEMES = {
    "light": Theme("#191919", "#666666", "#c2c2c2", "#257de0", "#b4b4b4"),
    "dark": Theme("#efefef", "#9c9c9c", "#474747", "#338ced", "#666666"),
}


def text(x: float, y: float, content: str, fill: str, extra: str = "") -> str:
    """Returns an SVG text element whose baseline starts at `x`, `y`."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" {extra}>{escape(content)}</text>'
    )


def bar(x: float, y: float, width: float, fill: str) -> str:
    """Returns a horizontal bar that is rounded at its end and square at the axis."""
    r = 4
    return (
        f'<path fill="{fill}" d="M{x:.1f} {y:.1f}h{width - r:.1f}a{r} {r} 0 0 1 {r} {r}'
        f'v{BAR - 2 * r}a{r} {r} 0 0 1 -{r} {r}h-{width - r:.1f}z"/>'
    )


def draw_model(
    model: dict[str, Any],
    batch_sizes: list[int],
    top: float,
    scale: float,
    theme: Theme,
) -> list[str]:
    """Returns the elements of one model: a panel per batch size with a bar per engine."""
    bottom = top + HEADER + ROW * len(model["engines"])
    out = [
        text(
            0, top + 15, model["name"], theme.text, 'font-size="15" font-weight="600"'
        ),
        text(WIDTH, top + 15, model["note"], theme.muted, 'text-anchor="end"'),
    ]
    # A model that ran only at the first batch sizes has fewer times, and so fewer panels.
    columns = len(model["engines"][0]["ms"])
    limits = model.get("limit_ms")
    for column, batch in enumerate(batch_sizes[:columns]):
        x = LABEL_WIDTH + column * PANEL_WIDTH
        out.append(
            text(x, top + 38, f"Batch size {batch}", theme.text, 'font-weight="600"')
        )
        for row, engine in enumerate(model["engines"]):
            y = top + HEADER + row * ROW + (ROW - BAR) / 2
            ours = engine["name"] == "Obelisk"
            weight = 'font-weight="600"' if ours else ""
            if column == 0:
                out.append(text(0, y + 11, engine["name"], theme.text, weight))
            ms = engine["ms"][column]
            if math.isnan(ms):
                out.append(text(x + 6, y + 11, "not run", theme.muted))
                continue
            out.append(bar(x, y, ms * scale, theme.obelisk if ours else theme.others))
            out.append(
                text(x + ms * scale + 6, y + 11, f"{ms:.3f}", theme.text, weight)
            )
        out.append(
            f'<path stroke="{theme.axis}" d="M{x:.1f} {top + HEADER}V{bottom}"/>'
        )
        if limits is None:
            continue
        limit = limits[column]
        at = x + limit * scale
        out += [
            f'<path stroke="{theme.muted}" stroke-width="1.5" stroke-dasharray="6 4" '
            f'd="M{at:.1f} {top + HEADER - 4}V{bottom}"/>',
            text(
                x,
                top + HEADER - 9,
                f"memory limit {limit:.3f}",
                theme.muted,
                'font-size="11"',
            ),
        ]
    return out


def draw_gpu(gpu: dict[str, Any], batch_sizes: list[int], theme: Theme) -> str:
    """Returns the graph of one GPU as an SVG document. All its bars have the same scale."""
    times = [ms for m in gpu["models"] for e in m["engines"] for ms in e["ms"]]
    scale = (PANEL_WIDTH - VALUE_WIDTH) / max(ms for ms in times if not math.isnan(ms))
    title = f"{gpu['name']}: milliseconds per output token, lower is better"
    body = [text(0, 14, title, theme.muted)]
    top = 34.0
    for model in gpu["models"]:
        body += draw_model(model, batch_sizes, top, scale, theme)
        top += HEADER + ROW * len(model["engines"]) + MODEL_GAP
    height = top - MODEL_GAP + 4
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" '
            f'width="{WIDTH}" height="{height:.0f}" fill="none" font-size="13" '
            'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
            f"<title>{escape(title)}</title>",
            *body,
            "</svg>\n",
        ]
    )


def main() -> None:
    """Writes the graphs of all GPUs."""
    results = tomllib.loads((DOCS / "benchmarking/decode.toml").read_text())
    for gpu in results["gpus"]:
        for scheme, theme in THEMES.items():
            path = DOCS / f"assets/decode-{gpu['id']}-{scheme}.svg"
            path.write_text(draw_gpu(gpu, results["batch_sizes"], theme))


if __name__ == "__main__":
    main()
