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
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass

from harness.config import (
    BENCH_DIR,
    CONFIGS,
    REFERENCE_LEN,
    EngineCatalog,
    EngineConfig,
    pinned_revision,
    slug,
)
from harness.gpu import GpuProfile

from .display import SetupDisplay, Status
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
    stored_references: Collection[str] = (),
) -> list[Component]:
    """What a run of these engines on these models needs, in the order of installation.

    Args:
        catalog: The engines there are, one of which generates the reference tokens.
        engines: The engines of the run.
        models: The models of the run.
        profile: The GPU of the machine.
        stored_references: The models whose reference tokens the laptop has. If it has all of them,
            the machine does not need the venv that generates them.
    """
    checked = [e for e in engines if e.is_checked]
    components = _declared(engines, profile)
    # venv name -> an engine that says what goes in it, and the engines that need it.
    venvs = {
        e.env: (e, {o.name for o in engines if o.env == e.env})
        for e in engines
        if e.kind != "fake"
    }
    if checked and not set(models) <= set(stored_references):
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
    revision = pinned_revision(model)
    download = (
        f"uvx --from huggingface_hub hf download {shlex.quote(model)}"
        # Llama and GPT-OSS repositories hold the weights again, in formats that no engine reads.
        f" --revision {revision} --exclude 'original/*' --exclude 'metal/*'"
    )
    # A download by commit does not say what `main` is, and engines ask the cache for that.
    name_it = f"mkdir -p {entry}/refs && printf %s {revision} > {entry}/refs/main"
    # The download also caches the list of all files. huggingface_hub compares a snapshot with it
    # when it is offline, and would refuse the one without the excluded files as incomplete.
    forget_list = f"rm -rf {entry}/trees"
    return _stamped(
        f"checkpoint {slug(model)}",
        [download, name_it, forget_list],
        f"{entry}/.obelisk-bench-complete",
        f"{model}@{revision}",
        f"{model} at {revision[:8]}",
        None,
    )


@dataclass(frozen=True)
class ReferenceStamp:
    """Where the reference tokens of a model are, and what they were generated from."""

    tokens: str
    """The file with the tokens. Like `path` relative to the benchmark's directory."""
    path: str
    """The file with the digest, which is written after the tokens."""
    inputs: str

    @property
    def digest(self) -> str:
        return _digest(self.inputs)


def reference_component_name(model: str) -> str:
    """The name of the component that is the reference tokens of a model."""
    return f"reference tokens {slug(model)}"


def reference_stamp(model: str, catalog: EngineCatalog) -> ReferenceStamp:
    """Identifies the reference tokens that the current configuration gives for a model."""
    reference = catalog.reference_engine()
    # The prompts and the decoding are in that file.
    inputs = "\0".join(
        [
            _generate_reference(model, reference),
            pinned_revision(model),
            *reference.packages,
            (BENCH_DIR / "harness" / "reference_tokens.py").read_text(),
        ]
    )
    name = f"reference/{slug(model)}"
    return ReferenceStamp(f"{name}.json", f"{name}.complete", inputs)


def _generate_reference(model: str, reference: EngineConfig) -> str:
    return (
        f"HF_HUB_OFFLINE=1 envs/{reference.env}/bin/python -m harness.reference_tokens"
        f" {shlex.quote(model)} {REFERENCE_LEN}"
    )


def _reference_tokens(model: str, catalog: EngineCatalog, users: set[str]) -> Component:
    stamp = reference_stamp(model, catalog)
    return _stamped(
        reference_component_name(model),
        [_generate_reference(model, catalog.reference_engine())],
        stamp.path,
        stamp.inputs,
        "by HuggingFace",
        users,
    )


def _digest(inputs: str) -> str:
    return hashlib.sha256(inputs.encode()).hexdigest()[:16]


def _stamped(
    name: str,
    steps: Sequence[str],
    stamp: str,
    inputs: str,
    shown_as: str,
    users: set[str] | None,
) -> Component:
    """A component whose install steps end with writing the digest of `inputs` to `stamp`."""
    digest = _digest(inputs)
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
    """Checks every component and shows the table. Changes nothing on the machine."""
    with _display(components) as display:
        return _check_all(machine, components, display)


def install_missing(
    machine: RemoteMachine, components: Sequence[Component]
) -> list[CheckResult]:
    """Checks every component, installs what is missing and returns what is there afterwards.

    A failed installation does not stop the others: the engines that do not need it can still run.
    """
    with _display(components) as display:
        results = _check_all(machine, components, display)
        if any(
            not r.ok and not r.component.install and not r.component.engines
            for r in results
        ):
            # Installing takes minutes on a machine that is billed, and would be useless.
            return results
        if any(not r.ok and r.component.install for r in results):
            display.checked()
        return [
            r if r.ok or not r.component.install else _install(machine, r, display)
            for r in results
        ]


def _display(components: Sequence[Component]) -> SetupDisplay:
    return SetupDisplay([(c.name, c.shown_as or c.needed) for c in components])


def _check_all(
    machine: RemoteMachine, components: Sequence[Component], display: SetupDisplay
) -> list[CheckResult]:
    results = []
    for component in components:
        display.update(component.name, Status.CHECKING)
        result = check(machine, component)
        results.append(result)
        if result.ok:
            display.update(component.name, Status.READY, found=result.found)
        elif component.install:
            display.update(component.name, Status.TO_INSTALL, found=result.found)
        else:
            display.update(
                component.name, Status.BLOCKED, found=result.found, note=component.hint
            )
    return results


def _install(
    machine: RemoteMachine, missing: CheckResult, display: SetupDisplay
) -> CheckResult:
    component = missing.component
    assert component.install is not None
    log = f"logs/install-{component.name.replace(' ', '-')}.log"
    display.installing(component.name)
    # Often enough that the lines under the table look alive.
    status = machine.run_job(
        component.install, log, on_output=display.output, longest_pause_s=2
    )
    # The check decides, not the exit status: an installer may succeed without installing what
    # was asked for.
    result = check(machine, component)
    if result.ok:
        display.update(component.name, Status.INSTALLED, found=result.found)
    else:
        display.failed(component.name, log, status, found=result.found)
    return result
