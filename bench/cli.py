#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Sets up a GPU machine, runs the benchmark on it and fetches the results.

    bench/cli.py check   --host user@host[:port]     what is missing there; changes nothing
    bench/cli.py setup   --host user@host[:port]     install what is missing
    bench/cli.py run     --host user@host[:port]     set up, benchmark, fetch the results
    bench/cli.py run     --new-pod                   the same on a RunPod pod, then terminate it
    bench/cli.py run     --local --engines fake      on this machine, which must be set up
    bench/cli.py fetch   --host user@host RUN_ID     fetch the results of a run again
    bench/cli.py report  bench/results/RUN_ID        show the tables of a recorded run
    bench/cli.py compile                             only compile the megakernels
    bench/cli.py gpus                                list RunPod's GPUs
    bench/cli.py down    POD_ID                      terminate a pod that was kept

`--host` takes any machine that ssh reaches without a password, a kept pod included. See README.md.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import tempfile
import urllib.error
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from harness import report
from harness import run as harness_run
from harness.config import BENCH_DIR, CONFIGS, EngineCatalog, EngineConfig, Workload
from harness.gpu import GpuProfile, load_profiles, profile_of
from harness.results import load_results
from machine import runpod
from machine.components import CheckResult, check_all, components_for, install_missing
from machine.remote import RemoteMachine, SshAddress
from machine.runpod import RunPod, log

REPO = BENCH_DIR.parent
ARTIFACTS = BENCH_DIR / "artifacts"


# =======================================================================
# WHAT TO RUN
# =======================================================================


@dataclass(frozen=True)
class Selection:
    """The part of configs/ that the command line selects."""

    workload_name: str
    workload: Workload
    catalog: EngineCatalog
    engines: list[EngineConfig]
    models: list[str]

    @classmethod
    def of(cls, args: argparse.Namespace) -> Selection:
        workload = Workload.load(CONFIGS / "workloads" / f"{args.workload}.toml")
        catalog = EngineCatalog.load(CONFIGS / "engines.toml")
        engines = catalog.select(args.engines)
        for engine in engines:
            engine.check_workload(workload)
        return cls(
            args.workload, workload, catalog, engines, args.models or workload.models
        )

    def check_gpu(self, profile: GpuProfile) -> None:
        for engine in self.engines:
            if engine.architecture not in (None, profile.architecture):
                raise SystemExit(
                    f"engine {engine.name!r} only runs on {engine.architecture}, "
                    f"and {profile.name} is {profile.architecture}"
                )

    @property
    def uses_obelisk(self) -> bool:
        return any(e.kind == "obelisk" for e in self.engines)

    def remote_command(self, run_id: str) -> str:
        names = [e.name for e in self.engines]
        return shlex.join(
            [
                *("envs/harness/bin/python", "-m", "harness.run", "--run-id", run_id),
                *(
                    "--workload",
                    self.workload_name,
                    "--engines",
                    *names,
                    "--models",
                    *self.models,
                ),
            ]
        )


def compile_command(selection: Selection) -> list[str]:
    """How to compile the megakernels of a run. Fails if the GPU machine would build them with
    another Mojo than the one that the compiler is developed against."""
    lock = (REPO / "pixi.lock").read_text()
    for engine in selection.engines:
        for package in engine.packages if engine.kind == "obelisk" else ():
            name, _, version = package.partition("==")
            if version and f"/{name}-{version}-" not in lock:
                raise SystemExit(
                    f"engine {engine.name!r} pins {package}, which is not what pixi.lock has"
                )
    return [
        *(
            "pixi",
            "run",
            "python",
            str(BENCH_DIR / "machine" / "compile_megakernels.py"),
        ),
        *("--models", *selection.models),
        *("--batches", *map(str, selection.workload.batch_sizes)),
        *(
            "--max-seq-len",
            str(selection.workload.max_model_len),
            "--out",
            str(ARTIFACTS),
        ),
    ]


def compile_megakernels(selection: Selection) -> None:
    """Compiles the megakernels of a run into `artifacts/`, from the working tree."""
    command = compile_command(selection)
    shutil.rmtree(ARTIFACTS, ignore_errors=True)
    subprocess.run(["cargo", "build", "-p", "obelisk-py"], cwd=REPO, check=True)
    subprocess.run(command, cwd=REPO, check=True)


# =======================================================================
# WHERE TO RUN
# =======================================================================


@contextmanager
def reach_machine(
    args: argparse.Namespace, *, keep_pod: bool = False
) -> Iterator[RemoteMachine]:
    """The machine that the command line names, creating the pod if it asks for one."""
    if args.host:
        machine = RemoteMachine.over_ssh(SshAddress.parse(args.host, args.key))
        machine.wait_until_reachable(timeout_s=0)
        yield machine
        return
    config, profile = _pod_config(args)
    api = RunPod.from_environment()
    runpod.check_catalog(api, profile)
    request = config.request(profile, datetime.now(UTC))
    with (
        runpod.new_pod(api, request, keep=keep_pod) as pod_id,
        tempfile.TemporaryDirectory() as tmp,
    ):
        address = api.wait_for_ssh(pod_id, config.key_path)
        # Addresses of pods are used again with other host keys, hence a fresh file.
        machine = RemoteMachine.over_ssh(address, Path(tmp) / "known_hosts")
        machine.wait_until_reachable(timeout_s=600)
        log(f"connected: {machine.name}")
        yield machine


def _pod_config(args: argparse.Namespace) -> tuple[runpod.PodConfig, GpuProfile]:
    config = runpod.PodConfig.load(CONFIGS / "runpod.toml")
    return config, _profile(args.gpu or config.gpu)


def _profile(name: str) -> GpuProfile:
    profiles = load_profiles()
    if name not in profiles:
        raise SystemExit(f"no GPU profile {name!r}; known: {sorted(profiles)}")
    return profiles[name]


def expected_gpu(args: argparse.Namespace, machine: RemoteMachine) -> GpuProfile:
    """The profile to check the machine against: the one asked for, or else that of its GPU."""
    if args.gpu:
        return _profile(args.gpu)
    if not args.host:
        return _pod_config(args)[1]
    done = machine.run("nvidia-smi -i 0 --query-gpu=name --format=csv,noheader")
    name = done.stdout.decode(errors="replace").strip()
    profile = profile_of(name) if done.returncode == 0 else None
    if profile is None:
        found = (
            f"its GPU {name!r} has no profile in configs/gpus.toml"
            if name
            else "nvidia-smi finds no GPU"
        )
        raise SystemExit(f"{machine.name}: {found}")
    return profile


# =======================================================================
# COMMANDS
# =======================================================================


def cmd_check(args: argparse.Namespace) -> None:
    """Prints what is missing on a machine, which it does not change."""
    selection = Selection.of(args)
    with reach_machine(args) as machine:
        profile = expected_gpu(args, machine)
        selection.check_gpu(profile)
        results = check_all(
            machine,
            components_for(
                selection.catalog, selection.engines, selection.models, profile
            ),
        )
    _fail_if_missing(results)


def cmd_setup(args: argparse.Namespace) -> None:
    """Installs what is missing. A pod created for this is kept."""
    selection = Selection.of(args)
    with reach_machine(args, keep_pod=True) as machine:
        _fail_if_missing(_set_up(args, selection, machine))


def _set_up(
    args: argparse.Namespace, selection: Selection, machine: RemoteMachine
) -> list[CheckResult]:
    profile = expected_gpu(args, machine)
    selection.check_gpu(profile)
    # The install scripts and the generator of the reference tokens are part of the harness.
    machine.upload([(BENCH_DIR / "harness", "harness"), (CONFIGS, "configs")])
    return install_missing(
        machine,
        components_for(selection.catalog, selection.engines, selection.models, profile),
    )


def _fail_if_missing(results: Sequence[CheckResult]) -> None:
    if missing := [r.component.name for r in results if not r.ok]:
        raise SystemExit(f"missing: {', '.join(missing)}")


def cmd_run(args: argparse.Namespace) -> None:
    """Sets a machine up, benchmarks on it and fetches the results."""
    selection = Selection.of(args)
    run_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    if args.dry_run:
        _dry_run(args, selection, run_id)
        return
    if args.local:
        harness_run.run(
            run_id,
            selection.workload_name,
            [e.name for e in selection.engines],
            selection.models,
        )
        return
    # Everything that can fail without a machine comes before one is billed.
    if args.new_pod:
        selection.check_gpu(_pod_config(args)[1])
        RunPod.from_environment()
    if selection.uses_obelisk:
        compile_megakernels(selection)

    with reach_machine(args, keep_pod=args.keep_pod) as machine:
        _drop_blocked(selection, _set_up(args, selection, machine))
        if selection.uses_obelisk:
            machine.upload([(ARTIFACTS, "artifacts"), (REPO / "obelisk", "obelisk")])
        log(f"run {run_id}")
        try:
            status = machine.run_job(
                selection.remote_command(run_id), f"results/{run_id}/run.log"
            )
        except KeyboardInterrupt:
            log(
                "the run goes on unless its pod is terminated; "
                f"fetch it later with: fetch --host ... {run_id}"
            )
            raise
        run_dir = machine.download(f"results/{run_id}", harness_run.RESULTS)
        log(f"finished with status {status}; results in {run_dir}")
        if status != 0:
            raise SystemExit(status)


def _drop_blocked(selection: Selection, results: Sequence[CheckResult]) -> None:
    """Goes on if only some engines lack something: those are then recorded as failed."""
    missing = [r.component for r in results if not r.ok]
    blocked = {
        e.name
        for e in selection.engines
        if any(c.engines is None or e.name in c.engines for c in missing)
    }
    if blocked == {e.name for e in selection.engines}:
        _fail_if_missing(results)
    if blocked:
        log(f"these engines lack something and will probably fail: {sorted(blocked)}")


def _dry_run(args: argparse.Namespace, selection: Selection, run_id: str) -> None:
    """Prints what `run` would do. Needs neither the network nor a key."""
    if args.local:
        print("machine: this one")
    elif args.host:
        print("machine:", shlex.join(SshAddress.parse(args.host, args.key).command()))
        if not args.gpu:
            print(
                "The GPU is only known after connecting; the table assumes the one in runpod.toml."
            )
    config, profile = _pod_config(args)
    selection.check_gpu(profile)
    if args.new_pod:
        print("POST", runpod.API + "/pods")
        print(
            json.dumps(
                runpod.redacted(config.request(profile, datetime.now(UTC))), indent=2
            )
        )
    if selection.uses_obelisk:
        print("\ncompile here:", shlex.join(compile_command(selection)))
    if not args.local:
        print("\ncheck there, and install if missing:")
        for c in components_for(
            selection.catalog, selection.engines, selection.models, profile
        ):
            print(
                f"  {c.name}: {c.shown_as or c.needed}"
                + ("" if c.install else " (cannot be installed)")
            )
    print("\nrun:", selection.remote_command(run_id))


def cmd_fetch(args: argparse.Namespace) -> None:
    """Fetches the results of a run that this laptop did not wait for."""
    if Path(args.run_id).name != args.run_id:
        raise SystemExit(f"{args.run_id!r} is not a run id")
    with reach_machine(args) as machine:
        print(machine.download(f"results/{args.run_id}", harness_run.RESULTS))


def cmd_report(args: argparse.Namespace) -> None:
    """Shows the tables of a recorded run, by default without writing to it."""
    if args.write:
        report.write_report(args.run_dir)
    else:
        print(report.summary_markdown(load_results(args.run_dir)))


def cmd_compile(args: argparse.Namespace) -> None:
    """Compiles the megakernels, for example to see that they compile before a run."""
    selection = Selection.of(args)
    if not selection.uses_obelisk:
        raise SystemExit("no Obelisk engine is selected")
    compile_megakernels(selection)


def cmd_gpus(_: argparse.Namespace) -> None:
    """Prints RunPod's catalogue of GPUs."""
    for gpu in RunPod.from_environment().gpu_types():
        print(json.dumps(gpu))


def cmd_down(args: argparse.Namespace) -> None:
    """Terminates a pod that was kept."""
    RunPod.from_environment().terminate_own(args.pod_id)
    log(f"terminated {args.pod_id}")


# =======================================================================
# COMMAND LINE
# =======================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Reads the command line. The function of the command ends up in `function`."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument(
        "--workload",
        default="decode",
        help="a file in configs/workloads, without .toml",
    )
    selection.add_argument(
        "--engines",
        nargs="+",
        help="default: every enabled one in configs/engines.toml",
    )
    selection.add_argument("--models", nargs="+", help="default: those of the workload")

    def command(
        name: str,
        function: Callable[[argparse.Namespace], None],
        help: str,
        *parents: argparse.ArgumentParser,
    ) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help, parents=parents)
        sub.set_defaults(function=function)
        return sub

    def add_machine(
        sub: argparse.ArgumentParser, *, new_pod: bool = False, local: bool = False
    ) -> None:
        where = sub.add_mutually_exclusive_group(required=True)
        where.add_argument("--host", metavar="[USER@]HOST[:PORT]")
        if new_pod:
            where.add_argument(
                "--new-pod",
                action="store_true",
                help="create the pod in configs/runpod.toml",
            )
        if local:
            where.add_argument(
                "--local", action="store_true", help="this machine, as it is"
            )
        sub.add_argument(
            "--key",
            type=Path,
            help="ssh key for --host, default ssh's own configuration",
        )
        sub.add_argument(
            "--gpu",
            help="the GPU that the machine must have, a profile in configs/gpus.toml",
        )

    add_machine(command("check", cmd_check, "report what is missing", selection))
    add_machine(
        command("setup", cmd_setup, "install what is missing", selection), new_pod=True
    )
    run = command("run", cmd_run, "set up, benchmark and fetch the results", selection)
    add_machine(run, new_pod=True, local=True)
    run.add_argument(
        "--keep-pod",
        action="store_true",
        help="do not terminate the pod; it still stops by itself",
    )
    run.add_argument(
        "--dry-run", action="store_true", help="only print what would be done"
    )
    fetch = command("fetch", cmd_fetch, "fetch the results of a run")
    add_machine(fetch)
    fetch.add_argument("run_id")
    show = command("report", cmd_report, "show the tables of a recorded run")
    show.add_argument("run_dir", type=Path)
    show.add_argument(
        "--write",
        action="store_true",
        help="also write summary.md and metrics.json there",
    )
    command("compile", cmd_compile, "only compile the megakernels", selection)
    command("gpus", cmd_gpus, "list RunPod's GPUs")
    command("down", cmd_down, "terminate a pod that this tool created").add_argument(
        "pod_id"
    )
    return parser.parse_args(argv)


def main() -> None:
    """Runs one command."""
    args = parse_args()
    try:
        args.function(args)
    except urllib.error.URLError as error:
        raise SystemExit(f"RunPod: {error}") from error


if __name__ == "__main__":
    main()
