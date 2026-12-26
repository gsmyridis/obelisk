"""What a GPU machine needs for a run: checked, installed where missing, and shown as a table.

A component has a check command that changes nothing and an optional install command. Most are
declared in configs/dependencies.toml. The others follow from the run: a venv per engine, because
each pins its own torch and CUDA stack, a checkpoint per model, and the reference tokens of a model
if an engine must reproduce them.

What is installed for a run leaves a stamp, written last, that identifies what went into it. An
interrupted installation therefore counts as missing, and a changed package list as outdated.
"""

from __future__ import annotations

import hashlib
import re
import shlex
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from harness.config import BENCH_DIR, CONFIGS, EngineCatalog, EngineConfig, slug
from harness.gpu import GpuProfile

from .remote import RemoteMachine

# =======================================================================
# COMPONENTS
# =======================================================================


@dataclass(frozen=True)
class Component:
    """One thing that must be on the machine."""

    name: str
    needed: str
    """`any`, or an operator and a value: `>= 580`."""
    check: str
    """Prints the version or value found on its first line, and nothing if there is none. A second
    line replaces the first in the table."""
    install: str | None = None
    hint: str = ""
    """What the user can do if there is no install command."""
    engines: frozenset[str] | None = None
    """The engines that need it. None means that no run works without it."""
    shown_as: str | None = None
    """Replaces `needed` in the table, for values that mean nothing to a reader."""

    def accepts(self, found: str) -> bool:
        if self.needed == "any":
            return bool(found)
        operator, _, wanted = self.needed.partition(" ")
        if operator == "==":
            return found == wanted
        if not re.search(r"\d", found):
            return False
        have, want = _numbers(found), _numbers(wanted)
        # Pad, so that 13 and 13.0 are the same version.
        length = max(len(have), len(want))
        have, want = (v + [0] * (length - len(v)) for v in (have, want))
        return {">=": have >= want, "<=": have <= want}[operator]


def _numbers(version: str) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", version)]


def components_for(
    catalog: EngineCatalog,
    engines: Sequence[EngineConfig],
    models: Sequence[str],
    profile: GpuProfile,
) -> list[Component]:
    """What a run of these engines on these models needs, in the order of installation."""
    checked = [e for e in engines if e.is_checked]
    components = _declared(engines, profile)
    # venv name -> an engine that says what goes in it, and the engines that need it.
    venvs = {
        e.env: (e, {o.name for o in engines if o.env == e.env})
        for e in engines
        if e.kind != "fake"
    }
    if checked:
        reference = catalog.reference_engine()
        users = venvs.get(reference.env, (reference, set()))[1] | {
            e.name for e in checked
        }
        venvs[reference.env] = (reference, users)
    components += [
        _venv(engine, users, catalog.python) for engine, users in venvs.values()
    ]
    for model in models:
        components.append(_checkpoint(model))
        if checked:
            components.append(
                _reference_tokens(model, catalog, {e.name for e in checked})
            )
    return components


def _declared(engines: Sequence[EngineConfig], profile: GpuProfile) -> list[Component]:
    tables = tomllib.loads((CONFIGS / "dependencies.toml").read_text())
    components = []
    for name, table in tables.items():
        kinds = table.pop("kinds", None)
        users = (
            None
            if kinds is None
            else frozenset(e.name for e in engines if e.kind in kinds)
        )
        if users is None or users:
            needed = table.pop("needed").format(**asdict(profile))
            components.append(
                Component(name=name, needed=needed, engines=users, **table)
            )
    return components


def _venv(engine: EngineConfig, users: set[str], python: str) -> Component:
    directory, script = f"envs/{engine.env}", engine.install_script
    script_text = (BENCH_DIR / script).read_text() if script else ""
    steps = [f"rm -rf {directory}", f"uv venv --python {python} {directory}"]
    if engine.packages:
        # --torch-backend=auto picks the PyTorch wheel index that matches the CUDA of the driver.
        install = [
            "uv",
            "pip",
            "install",
            "--python",
            f"{directory}/bin/python",
            "--torch-backend=auto",
        ]
        steps.append(shlex.join([*install, *engine.uv_args, *engine.packages]))
    if script:
        steps.append(f"bash {script} {directory}")
    needs = " ".join(engine.packages) or f"built by {script}"
    return _stamped(
        f"venv {engine.env}",
        steps,
        f"{directory}/.installed",
        "\0".join([*steps, script_text]),
        needs,
        users,
    )


def _checkpoint(model: str) -> Component:
    # In the cache entry, so that it is deleted together with the weights.
    entry = f'"$HF_HOME"/hub/models--{slug(model)}'
    download = f"uvx --from huggingface_hub hf download {shlex.quote(model)}"
    return _stamped(
        f"checkpoint {slug(model)}",
        [download],
        f"{entry}/.obelisk-bench-complete",
        model,
        model,
        None,
    )


def _reference_tokens(model: str, catalog: EngineCatalog, users: set[str]) -> Component:
    reference = catalog.reference_engine()
    generate = f"envs/{reference.env}/bin/python -m harness.reference_tokens {shlex.quote(model)}"
    # The prompts and the decoding are in that file.
    inputs = "\0".join(
        [
            model,
            *reference.packages,
            (BENCH_DIR / "harness" / "reference_tokens.py").read_text(),
        ]
    )
    stamp = f"reference/{slug(model)}.complete"
    return _stamped(
        f"reference tokens {slug(model)}",
        [generate],
        stamp,
        inputs,
        "by HuggingFace",
        users,
    )


def _stamped(
    name: str,
    steps: Sequence[str],
    stamp: str,
    inputs: str,
    shown_as: str,
    users: set[str] | None,
) -> Component:
    """A component whose install steps end with writing the digest of `inputs` to `stamp`."""
    digest = hashlib.sha256(inputs.encode()).hexdigest()[:16]
    return Component(
        name=name,
        needed=f"== {digest}",
        check=(
            f"cat {stamp} && if grep -qx {digest} {stamp}; "
            "then echo installed; else echo outdated; fi"
        ),
        install="\n".join(["set -e", *steps, f"echo {digest} > {stamp}"]),
        engines=None if users is None else frozenset(users),
        shown_as=shown_as,
    )


# =======================================================================
# CHECK AND INSTALL
# =======================================================================


@dataclass(frozen=True)
class CheckResult:
    """What a check found on the machine."""

    component: Component
    found: str
    """As shown to the user. Empty if there is nothing."""
    ok: bool


def check(machine: RemoteMachine, component: Component) -> CheckResult:
    """Looks for one component on the machine."""
    done = machine.run(component.check)
    if done.returncode == 255:
        # The status of ssh's own failures, which say nothing about the component.
        raise SystemExit(f"lost the connection to {machine.name}")
    lines = done.stdout.decode(errors="replace").strip().splitlines()
    return CheckResult(
        component,
        lines[-1] if lines else "",
        bool(lines) and component.accepts(lines[0].strip()),
    )


def check_all(
    machine: RemoteMachine, components: Sequence[Component]
) -> list[CheckResult]:
    """Checks every component and prints the table. Changes nothing on the machine."""
    results = [check(machine, c) for c in components]
    print(table(results, _planned_action))
    return results


def install_missing(
    machine: RemoteMachine, components: Sequence[Component]
) -> list[CheckResult]:
    """Checks, installs what is missing, checks again, and returns the last results.

    A failed installation does not stop the others: the engines that do not need it can still run.
    """
    first = check_all(machine, components)
    if all(r.ok for r in first):
        return first
    if blocked := [
        r.component.name
        for r in first
        if not r.ok and not r.component.install and not r.component.engines
    ]:
        # Installing takes minutes on a machine that is billed, and would be useless.
        print(f"cannot be installed: {', '.join(blocked)}")
        return first
    for result in first:
        if not result.ok and result.component.install:
            print(f"── install {result.component.name}", flush=True)
            log = f"logs/install-{result.component.name.replace(' ', '-')}.log"
            status = machine.run_job(result.component.install, log)
            if status != 0:
                print(
                    f"!! failed with status {status}, see {log} on the machine",
                    flush=True,
                )
    was_ok = {r.component.name for r in first if r.ok}

    def action(result: CheckResult) -> str:
        if result.ok:
            return "none" if result.component.name in was_ok else "installed"
        return "FAILED" if result.component.install else result.component.hint

    last = [check(machine, c) for c in components]
    print(table(last, action))
    return last


def _planned_action(result: CheckResult) -> str:
    if result.ok:
        return "none"
    return "install" if result.component.install else result.component.hint


def table(results: Sequence[CheckResult], action: Callable[[CheckResult], str]) -> str:
    """The results as aligned text, with a last column that `action` fills."""
    rows = [("component", "needed", "found", "action")]
    rows += [
        (
            r.component.name,
            r.component.shown_as or r.component.needed,
            r.found or "missing",
            action(r),
        )
        for r in results
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    lines = [
        "  ".join(
            [*(cell.ljust(w) for cell, w in zip(row, widths, strict=False)), row[3]]
        )
        for row in rows
    ]
    lines.insert(1, "  ".join("-" * w for w in [*widths, 6]))
    return "\n".join(lines)
