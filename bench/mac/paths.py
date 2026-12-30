"""Where the Mac benchmark keeps things."""

from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
ENVS = BENCH / "envs"
GGUF = ENVS / "gguf"
RESULTS = BENCH / "results" / "mac"
