"""The reference tokens that the laptop keeps, so that a new pod does not generate them again.

Generating them takes minutes of a billed GPU, and they do not depend on the compiler. They are a
few megabytes, so after a machine has generated them the laptop fetches them, and uploads them to
the next one. Both sides have the same stamp, see `components.reference_stamp`: tokens of another
revision, other packages or another version of the generator are not used.

The GPU, its driver and unpinned dependencies are not in the stamp. They change how logits are
rounded, which the check allows for.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from harness.config import BENCH_DIR, EngineCatalog

from .components import CheckResult, reference_component_name, reference_stamp
from .remote import RemoteMachine

LAPTOP = BENCH_DIR
"""The directory whose `reference/` mirrors that of the machine."""


def stored_models(models: Sequence[str], catalog: EngineCatalog) -> list[str]:
    """The models whose reference tokens are here and up to date."""
    return [m for m in models if _is_stored(m, catalog)]


def _is_stored(model: str, catalog: EngineCatalog) -> bool:
    stamp = reference_stamp(model, catalog)
    try:
        found = (LAPTOP / stamp.path).read_text().strip()
    except FileNotFoundError:
        return False
    return found == stamp.digest and (LAPTOP / stamp.tokens).exists()


def upload(
    machine: RemoteMachine, models: Sequence[str], catalog: EngineCatalog
) -> None:
    """Copies the stored tokens of these models to the machine, where they count as installed."""
    # The stamp comes last, as in an installation.
    names = [
        name
        for stamp in (reference_stamp(m, catalog) for m in models)
        for name in (stamp.tokens, stamp.path)
    ]
    if names:
        machine.upload([(LAPTOP / name, name) for name in names])


def fetch_new(
    machine: RemoteMachine,
    models: Sequence[str],
    catalog: EngineCatalog,
    results: Sequence[CheckResult],
) -> list[str]:
    """Stores the tokens that the machine has and the laptop lacks.

    Args:
        machine: The machine, after its setup.
        models: The models of the run.
        catalog: The engines, one of which generates the tokens.
        results: What the setup found or installed.

    Returns:
        The models whose tokens were fetched.
    """
    ready = {r.component.name for r in results if r.ok}
    stored = stored_models(models, catalog)
    fetched = [
        m for m in models if m not in stored and reference_component_name(m) in ready
    ]
    for model in fetched:
        stamp = reference_stamp(model, catalog)
        # An old stamp next to new tokens would make them valid for inputs that they do not have.
        (LAPTOP / stamp.path).unlink(missing_ok=True)
        for name in (stamp.tokens, stamp.path):
            machine.download(name, LAPTOP / Path(name).parent)
    return fetched
